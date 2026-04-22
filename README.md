# Execution Workflow

This project consists of three main stages: data preprocessing, model structure learning and parameter estimation, and robust counterfactual explanation.

---

## Step 0: Environment Setup

Before running the pipeline, ensure that the required environment and dependencies are properly configured.

### 1. Python Version

This project is tested with:

```
Python 3.12
```

### 2. Install Dependencies

All required packages are specified in `requirements.txt`. Install them using:

```bash
pip install -r requirements.txt
```

### 3. Gurobi Setup (Required)

This project relies on the **Gurobi Optimizer** to solve the underlying optimization problems. A valid Gurobi license is required:

1. Install Gurobi (version ≥ 12.0.1)
2. Obtain a license file (`gurobi.lic`)
3. Configure the license path, for example:

```bash
export GRB_LICENSE_FILE=/path/to/gurobi.lic
```

To verify the installation:

```bash
python -c "import gurobipy as gp; print(gp.gurobi.version())"
```

### 4. Notes

* The `notears` dependency is pinned to a specific Git commit to ensure reproducible structure learning results.
* Gurobi is essential for Step 3 (counterfactual search). Without a valid license, the optimization process will not execute.

---

## Step 1: Data Splitting

The script `split_dataset.py` is used to process raw CSV datasets located in the `datasets/` directory. This step performs data normalization and prepares the dataset for subsequent probabilistic modeling and distance-based optimization.

### 1. Command

```bash
python split_dataset.py <dataset> [--test_size TEST_SIZE] [--random_state SEED]
```

### 2. Arguments

* `dataset` (positional): Name of the dataset to use. Available options: `banknote`, `diabetes`, `ionosphere`.
* `--test_size`: Proportion of the dataset used as the test set (default: `0.1`).
* `--random_state`: Random seed for reproducibility. If not specified, a seed is randomly generated.

### 3. Description

During this stage, feature values are standardized to stabilize numerical scales and facilitate subsequent estimation of class-conditional statistics. The dataset is split using **stratified sampling** to preserve class priors, ensuring consistency in posterior probability estimation.

### 4. Outputs

A timestamped directory will be created under `splits/`, containing:

* `train.csv` and `test.csv`: Preprocessed datasets.
* `scaler.pkl`: Fitted normalization object (Scikit-learn).
* `meta.ini`: Metadata including target variable and split configuration.

---

## Step 2: Model Training

The script `generate_model.py` trains a **Conditional Gaussian Network Classifier (CGNC)**, a generative probabilistic model that encodes feature dependencies through a directed acyclic graph (DAG).

### 1. Command

```bash
python generate_model.py <source_dir> --structure <NB|TAN|BAN> [options]
```

### 2. Arguments

* `source_dir` (positional): Path to the dataset split directory generated in Step 1.
* `-s`, `--structure` (requried): Structure type of the Bayesian network classifier:
  * `NB` (Naive Bayes): Assumes conditional independence among features given the class label.
  * `TAN` (Tree-Augmented Naive Bayes): Allows a tree-structured dependency among features based on class-conditional mutual information.
  * `BAN` (Bayesian Augmented Naive Bayes): Learns a general DAG structure using the NOTEARS algorithm with an acyclicity constraint.
* `-k`, `--max-parents`: (`-s=BAN` only) Maximum number of parents per node.
* `-o`, `--output_dir`: Output directory for model configuration files (default: `cgn_configs/`).

### 3. Description

In the CGNC framework, each continuous feature is modeled using a **class-conditional linear Gaussian distribution**:

$$
X_i \mid X_{P_i}, Y = c \sim \mathcal{N}(\mu_{i \mid c}, \sigma^2_{i \mid c}),
$$

where the conditional mean is expressed as a linear function of its parent variables:

$$
\mu_{i \mid c} = \sum_{j \in P_i} w_{ij}^{c} X_j + b_i^{c}.
$$

This formulation captures conditional dependencies among features while maintaining tractable likelihood computation. The class variable acts as a parent of all feature nodes, consistent with the CGNC structure.

### 4. Outputs

The trained model is exported as a JSON file containing:

* Graph structure (DAG)
* Class priors
* Regression coefficients and intercepts
* Conditional variances

This configuration fully specifies the generative classifier used in counterfactual search.

---

## Step 3: Counterfactual Explanation

The script `run_search.py` performs **structure-aware and robust counterfactual search** based on the trained CGNC model.

### 1. Command

```bash
python run_search.py <config_path> [options]
```

### 2. Arguments

* `config_path` (positional): Path to the CGNC model JSON file.
* `-th`, `--threshold`: Decision threshold $\tau$ for the positive class (default: `0.5`).
* `-b`, `--budget`: Robustness budget $\gamma$, defining the radius of the uncertainty set (default: `0.01`).
* `-tol`, `--tolerance`: Convergence tolerance level $\varphi$ for the cutting-set procedure; iteration stops when the maximum violation is below this value (default: `1e-3`).
* `-s`, `--shrink_rate`: (`-rlx` only) Contraction factor for bound tightening in piecewise relaxation (default: `0.5`).
* `-rlx`, `--relaxed`: Enable piecewise McCormick relaxation (QCQP -> MILP).
* `-sec`, `--sections`: (`-rlx` only) Number of partitions for piecewise McCormick relaxation (default: `20`).
* `-r`, `--random_state`: Random seed for selecting a factual instance.
* `-v`, `--verbose`: Enable detailed Gurobi solver output.

### 3. Description

This stage solves a **robust optimization problem** to generate counterfactual explanations.

Given a factual instance $x^{\text{fac}}$ such that:

$$
P(Y=1 \mid x^{\text{fac}}) < \tau,
$$

the goal is to find a minimal perturbation $x$ that satisfies:

$$
H(x) \geq \tau',
$$

where $H(x)$ is the log-relative likelihood.

The optimization objective minimizes the distance:

$$
d(x, x^{\text{fac}}) = \lVert \Sigma_0^{-1/2}(x - x^{\text{fac}}) \rVert_p,
$$

which corresponds to a **Mahalanobis-$\ell_p$ norm** defined in the whitened space of class $0$.

In this implementation, we fix $p=\infty$, resulting in a Mahalanobis-$\ell_\infty$ norm. This choice aligns with the experimental setting in the paper and enables the uncertainty set to be expressed as linear constraints in the optimization model.

### 4. Notes

* **Sample Selection**: Only test instances with $P(Y = 1 \mid x) < \tau$ are selected.
* **Search Domain**: Feature values are constrained within the 5th–95th percentile range of the training data.
* **Solver Requirement**: Gurobi must be installed and properly licensed (`gurobi.lic`).

---

## Robustness Formulation

To ensure stability under implementation uncertainty, the solution must satisfy:

$$
H(x + \delta) \geq \tau', \quad \forall \delta \in \mathcal{U}_\gamma,
$$

where the uncertainty set is defined as:

$$
\mathcal{U}_\gamma = \\{ \delta \mid \lVert \delta \rVert_{p, \Sigma_0^{-1/2}} \leq \gamma \\} .
$$

This results in a **semi-infinite optimization problem**, which is solved using a **cutting-set procedure**:

* The **Master Problem (MP)** optimizes over a finite set of adversarial scenarios
* The **Adversarial Problem (AP)** identifies worst-case perturbations
* The process iterates until convergence

---

## Optimization Details

Due to feature dependencies in CGNC, the resulting optimization problem naturally takes the form of a **nonconvex QCQP (Quadratically Constrained Quadratic Program)**.

Such problems do not, in general, guarantee global optimality. While modern solvers (e.g., Gurobi) can handle the QCQP formulation directly, the obtained solutions may be locally optimal.

To obtain theoretical guarantees, we further apply a **piecewise McCormick relaxation**, which transforms the original nonconvex problem into a **Mixed-Integer Linear Program (MILP)**. This reformulation enables global optimality guarantees under the relaxed model.

In practice, this introduces a trade-off:

* The **QCQP-based formulation** is significantly more efficient and scalable, but does not guarantee global optimality.
* The **MILP-based formulation** provides global optimality guarantees, but incurs substantially higher computational cost due to the introduction of integer variables.

---

## Summary

Unlike post-hoc counterfactual methods, this framework integrates:

* **Structural consistency** via CGNC (feature dependencies encoded in a DAG)
* **Distribution-aware distance metrics** via Mahalanobis whitening
* **Robust recourse guarantees** via adversarial optimization

This ensures that generated counterfactuals are not only minimal, but also **structurally coherent and robust to perturbations**.
