from gurobipy import GRB
from itertools import combinations_with_replacement
from pathlib import Path
from scipy.optimize import linprog
from scipy.special import logit
from scipy.stats import chi2, norm
import gurobipy as gp
import math
import numpy as np


class Solver:

    def __init__(self, gbc, license_path=None):

        self._license_path = None

        if license_path is not None:
            
            path = Path(license_path)
            if not path.is_file():
                raise ValueError('The specified license file \"%s\" does not exist or is not a valid file.' % license_path)
            self._license_path = path
    
        else:
            
            env_path = os.getenv("GRB_LICENSE_FILE")
            if env_path:
                path = Path(env_path)
                if path.is_file():
                    self._license_path = path
    
            if self._license_path is None:
                local_path = Path("gurobi.lic")
                if local_path.is_file():
                    self._license_path = local_path

        self._nodes = gbc.nodes
        self._num = len(self._nodes)
        self._alpha = [gbc.prior_prob(c) for c in {0, 1}]

        self._weights = np.zeros((self._num, self._num, 2))

        for i, j, c in np.ndindex(self._weights.shape):
            if i == j:
                self._weights[i, j, c] = 1.0
            elif (self._nodes[j], self._nodes[i]) in gbc.edges:
                self._weights[i, j, c] = -gbc.weight(self._nodes[i], self._nodes[j], c)

        self._bias = np.array([[gbc.bias(node, c) for c in {0, 1}] for node in self._nodes])
        self._std = np.array([[gbc.std(node, c) for c in {0, 1}] for node in self._nodes])

        self._pasets = list()
        self._bl_pairs = set()

        for i, node in enumerate(self._nodes):
            paset_add = {i} | set(map(gbc.index_of, gbc.par_nodes(node)))
            self._pasets.append(paset_add)
            self._bl_pairs |= set(combinations_with_replacement(sorted(paset_add), 2))
        
        self._joint_mean, _joint_cov = gbc.to_joint_gaussian(0)
        self._whitening = np.linalg.cholesky(np.linalg.inv(_joint_cov))

    
    def solve(self, factual, threshold=0.5, budget=0.05, tolerance=1e-6, init_lbs=None, init_ubs=None, shrink_rate=0.7, relaxed=False, sections=50, max_iter=100, verbose=False):

        pert_set = {tuple(np.zeros_like(factual))}
        c_factuals = list()
        runtime = 0.0
        mp_obj, ap_obj = None, None

        # confidence_level = np.sqrt(chi2.ppf(0.95, df=self._num))
        # confidence_level = 2
        # init_lbs, init_ubs = self._bounds(confidence_level, p=2.0, loc=self._joint_mean)

        with gp.Env(params=self._env_params(verbose=verbose, nonconvex=not relaxed)) as env:

            for t in range(1, max_iter + 1):

                rate = math.pow(shrink_rate, t - 1)
                lbs, ubs = init_lbs.copy(), init_ubs.copy()

                if t > 1:
                    for i in range(self._num):
                        x_star = c_factuals[-1][i]
                        lbs[i] = max(init_lbs[i], x_star - rate * (x_star - init_lbs[i]))
                        ubs[i] = min(init_ubs[i], x_star + rate * (init_ubs[i] - x_star))

                c_factual, mp_summary = self._master(env,
                                                     factual,
                                                     pert_set,
                                                     threshold,
                                                     (lbs, ubs),
                                                     sections=math.ceil(sections * rate),
                                                     warm_start=factual if t == 1 else c_factuals[-1],
                                                     verbose=True,
                                                     name='MP-%d' % t)

                if c_factual is None:
                    print('Infeasible')
                    break

                worst_pert, ap_summary = self._adversary(env,
                                                         c_factual,
                                                         threshold,
                                                         budget,
                                                         sections=sections,
                                                         verbose=True,
                                                         name='AP-%d' % t)
                
                c_factuals.append(c_factual)
                pert_set.add(tuple(worst_pert))

                runtime += mp_summary['Runtime']
                runtime += ap_summary['Runtime']

                mp_obj = mp_summary['ObjectiveValue']
                ap_obj = ap_summary['ObjectiveValue']
                
                if ap_obj <= tolerance:
                    break

        cert_ratio = 1.0

        with gp.Env(params=self._env_params(nonconvex=True)) as env:

            lower_ratio, upper_ratio = 0.0, 1.0

            while upper_ratio - lower_ratio > 1e-7:

                _, ver_summary = self._adversary(env,
                                                 c_factuals[-1],
                                                 threshold,
                                                 budget * cert_ratio)

                if ver_summary['ObjectiveValue'] <= 0:
                    lower_ratio = cert_ratio
                else:
                    upper_ratio = cert_ratio
                
                cert_ratio = (lower_ratio + upper_ratio) / 2
        
        return c_factuals, cert_ratio, runtime, mp_obj, ap_obj
    

    def _master(self, env, factual, pert_set, threshold, bounds, sections=None, warm_start=None, verbose=False, name='MP'):

        l_bounds, u_bounds = bounds
        
        if warm_start is None:
            warm_start = factual

        with gp.Model(name, env=env) as model:

            dist = model.addVar(lb=0, ub=np.inf, vtype=GRB.CONTINUOUS)
            x = model.addVars(self._num, lb=l_bounds, ub=u_bounds, vtype=GRB.CONTINUOUS, name='x')
            z = None

            for i in range(self._num):

                x[i].start = warm_start[i]

                Ax = gp.quicksum(self._whitening[i, j] * (x[j] - factual[j]) for j in range(self._num))
                model.addConstr(Ax <= dist)
                model.addConstr(-dist <= Ax)

            if model.Params.NonConvex == 0:

                v = np.linspace(l_bounds, u_bounds, sections + 1, axis=1)
                z, act = dict(), dict()
                
                for i in range(self._num):
                    idx = np.searchsorted(v[i], warm_start[i])
                    for r in range(sections):
                        act[i, r] = model.addVar(vtype=GRB.BINARY, name='act[%d,%d]' % (i, r))
                        act[i, r].start = int(r == idx)

                for j, k in self._bl_pairs:
                    bound_prods = np.outer([l_bounds[j], u_bounds[j]],
                                           [l_bounds[k], u_bounds[k]])
                    z[j, k] = model.addVar(lb=bound_prods.min(), ub=bound_prods.max(), vtype=GRB.CONTINUOUS, name='z[%d,%d]' % (j, k))
                    z[j, k].start = warm_start[j] * warm_start[k]

                for r in range(sections):

                    for j in range(self._num):

                        model.addGenConstrIndicator(act[j, r], True, x[j] >= v[j, r])
                        model.addGenConstrIndicator(act[j, r], True, x[j] <= v[j, r + 1])
                
                    for j, k in self._bl_pairs:

                        model.addGenConstrIndicator(act[j, r], True,
                                                    z[j, k] >= x[j] * v[k, 0] + v[j, r] * x[k] - v[j, r] * v[k, 0])
                        model.addGenConstrIndicator(act[j, r], True,
                                                    z[j, k] >= x[j] * v[k, sections] + v[j, r + 1] * x[k] - v[j, r + 1] * v[k, sections])
                        model.addGenConstrIndicator(act[j, r], True,
                                                    z[j, k] <= x[j] * v[k, sections] + v[j, r] * x[k] - v[j, r] * v[k, sections])
                        model.addGenConstrIndicator(act[j, r], True,
                                                    z[j, k] <= x[j] * v[k, 0] + v[j, r + 1] * x[k] - v[j, r + 1] * v[k, 0])
                
                model.addConstrs(gp.quicksum(act[j, r] for r in range(sections)) == 1 for j in range(self._num))

            model.addConstrs(self._rel_loglik(x, delta, relax_var=z) >= logit(threshold) for delta in pert_set)

            model.setObjective(dist, GRB.MINIMIZE)
            model.optimize()

            summary = Solver.extract_model_summary(model, show=verbose)
            c_factual = [x[i].X for i in range(self._num)] if summary['SolutionCount'] > 0 else None

        return c_factual, summary


    def _adversary(self, env, c_factual, threshold, budget, sections=None, verbose=False, name='AP'):

        l_bounds, u_bounds = self._bounds(budget, p=np.inf)

        with gp.Model(name, env=env) as model:

            delta = model.addVars(self._num, lb=l_bounds, ub=u_bounds, vtype=GRB.CONTINUOUS)
            eta = None
            
            for i in range(self._num):

                Ax = gp.quicksum(self._whitening[i, j] * delta[j] for j in range(self._num))
                model.addConstr(Ax <= budget)
                model.addConstr(-budget <= Ax)
            
            if model.Params.NonConvex == 0:

                v = np.linspace(l_bounds, u_bounds, sections + 1, axis=1)
                eta = dict()
                act = model.addVars(self._num, sections, vtype=GRB.BINARY)
                
                for j, k in self._bl_pairs:
                    bound_prods = np.outer([l_bounds[j], u_bounds[j]],
                                           [l_bounds[k], u_bounds[k]])
                    eta[j, k] = model.addVar(lb=bound_prods.min(), ub=bound_prods.max(), vtype=GRB.CONTINUOUS)

                for r in range(sections):

                    for j in range(self._num):
                        model.addGenConstrIndicator(act[j, r], True, delta[j] >= v[j, r])
                        model.addGenConstrIndicator(act[j, r], True, delta[j] <= v[j, r + 1])
                
                    for j, k in self._bl_pairs:
                        model.addGenConstrIndicator(act[j, r], True,
                                                    eta[j, k] >= delta[j] * v[k, 0] + v[j, r] * delta[k] - v[j, r] * v[k, 0])
                        model.addGenConstrIndicator(act[j, r], True,
                                                    eta[j, k] >= delta[j] * v[k, sections] + v[j, r + 1] * delta[k] - v[j, r + 1] * v[k, sections])
                        model.addGenConstrIndicator(act[j, r], True,
                                                    eta[j, k] <= delta[j] * v[k, sections] + v[j, r] * delta[k] - v[j, r] * v[k, sections])
                        model.addGenConstrIndicator(act[j, r], True,
                                                    eta[j, k] <= delta[j] * v[k, 0] + v[j, r + 1] * delta[k] - v[j, r + 1] * v[k, 0])
                
                model.addConstrs(gp.quicksum(act[j, r] for r in range(sections)) == 1 for j in range(self._num))

            model.setObjective(logit(threshold) - self._rel_loglik(delta, c_factual, relax_var=eta), GRB.MAXIMIZE)
            model.optimize()
            
            summary = Solver.extract_model_summary(model, show=verbose)
            delta_s = [delta[i].X for i in range(self._num)] if summary['SolutionCount'] > 0 else None

        return delta_s, summary


    def _rel_loglik(self, var, fixed, relax_var=None):

        expr_ctor = gp.QuadExpr if relax_var is None else gp.LinExpr
        rel_loglik = expr_ctor() # H

        for cls in {0, 1}:

            unnorm_loglik = expr_ctor() # h
            unnorm_loglik.addConstant(math.log(self._alpha[cls]))

            for i in range(self._num):

                dev_sq = expr_ctor() # D
                const_term = self._weights[i, :, cls].dot(fixed) - self._bias[i, cls] # xi

                for j in self._pasets[i]:
                    for k in self._pasets[i]:
                        dev_sq.add(self._weights[i, j, cls] *
                                   self._weights[i, k, cls] *
                                   (var[j] * var[k] if relax_var is None else relax_var[min(j, k), max(j, k)]))
                    dev_sq.add(2 * const_term * self._weights[i, j, cls] * var[j])
                dev_sq.addConstant(math.pow(const_term, 2))

                unnorm_loglik.addConstant(-math.log(self._std[i, cls]))
                unnorm_loglik.add(dev_sq / (2 * math.pow(self._std[i, cls], 2)), -1)

            rel_loglik.add(unnorm_loglik, 2 * cls - 1)

        return rel_loglik
    

    def _bounds(self, radius, p=2.0, loc=None):

        if p < 1:
            raise ValueError('Only p >= 1 is supported.')
        elif p == 1:
            q = np.inf
        elif p == np.inf:
            q = 1.0
        else:
            q = p / (p - 1)

        bounds = list()

        for c in np.eye(self._num): 
            bounds.append(np.linalg.norm(np.linalg.solve(self._whitening.T, c), ord=q))

        u_bounds = radius * np.array(bounds)
        l_bounds = -u_bounds

        if loc is not None:
            l_bounds += loc
            u_bounds += loc

        return l_bounds, u_bounds

    
    def _env_params(self, verbose=False, nonconvex=True):

        env_params = {'NonConvex': 2 if nonconvex else 0,
                      'MIPGap': 1e-2,
                      'FeasibilityTol': 1e-6,
                      'Threads': 0,
                      'Presolve': 0, # default
                      'Cuts': -1, # default
                      'TimeLimit': 3600,
                      'OutputFlag': verbose}

        if self._license_path is not None:

            license_keys = {'LICENSEID', 'WLSACCESSID', 'WLSSECRET'}

            with open(self._license_path, 'r') as f:

                for line in f:
                    if '=' in line:
                        key, value = map(str.strip, line.split('=', 1))
                        if key in license_keys:
                            env_params[key] = int(value) if key == 'LICENSEID' else value

            missing_keys = license_keys - set(env_params.keys())
            if missing_keys:
                raise ValueError('Missing license keys: %s' % missing_keys)

        return env_params


    @classmethod
    def extract_model_summary(cls, model, show=True):

        if model.status == GRB.Status.INFEASIBLE:

            model.computeIIS()
            model.write('model_IIS.ilp')

        summary = {'ModelName': model.ModelName,
                   'Runtime': model.Runtime,
                   'Status': model.Status,
                   'ObjectiveValue': model.ObjVal if model.SolCount > 0 else None,
                   'MIPGap': model.MIPGap if model.SolCount > 0 else None,
                   'NodeCount': model.NodeCount,
                   'IterationCount': model.IterCount,
                   'Bound': model.ObjBound,
                   'SolutionCount': model.SolCount}

        if show:
            print('%s> ' % summary['ModelName'], end='')
            s = list()
            for k, v in summary.items():
                if k != 'ModelName':
                    s.append('%s: NaN' % k if v is None else '%s: %g' % (k, v))
            print(' | '.join(s))

        return summary


    class ModelInfo:

        def __init__(self):

            keys = ['ModelName', 'Runtime', 'SolCount', 'Status', 'ObjVal', 'NodeCount', 'IterCount']
            self._info = {key: list() for key in keys}


        def update(self, model):

            s = list()
            
            for key in self._info:
            
                value = eval('model.%s' % key)
                self._info[key].append(value)
                s.append('%s: %s' % (key, value))
            
            print(' | '.join(s))


        def __getitem__(self, key):

            return self._info[key]


        def __len__(self):

            return len(self._info['ModelName'])
