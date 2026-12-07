from types import SimpleNamespace
from networkx import DiGraph
from core.coupling import cusp_derivative_coupling, linear_coupling
import numpy as np

class tipping_network(DiGraph):
    def __init__(self, incoming_graph_data=None, **attr):
        self._compiled = None
        DiGraph.__init__(self, incoming_graph_data=None, **attr)

    def get_tip_states( self, x):
        tipped = [self._node[i]['data'].tip_state()(x[i]) for i in self.nodes()]
        return np.array( tipped )

    def get_number_tipped( self, x):
        return np.count_nonzero( self.get_tip_states( x ) )

    # ---- every structural change invalidates the compiled arrays ----
    def add_element(self, tipping_element):
        self._compiled = None
        ind = self.number_of_nodes()
        super().add_node(ind, data=tipping_element)
        self._node[ind]['lambda_f'] = tipping_element.dxdt_diag()
        self._node[ind]['lambda_jac'] = tipping_element.jac_diag()

    def update_element(self, old_element_idx, new_element):
        self._compiled = None
        self.nodes[old_element_idx].clear()
        self.nodes[old_element_idx].update(data=new_element)
        self._node[old_element_idx]['lambda_f'] = new_element.dxdt_diag()
        self._node[old_element_idx]['lambda_jac'] = new_element.jac_diag()

    def add_coupling(self, from_id, to_id, coupling):
        self._compiled = None
        super().add_edge(from_id, to_id, data=coupling)
        self[from_id][to_id]['lambda_f'] = coupling.dxdt_cpl()
        self[from_id][to_id]['lambda_jac'] = coupling.jac_cpl()
        self[from_id][to_id]['lambda_jac_diag'] = coupling.jac_diag()

    def remove_edge(self, u, v):
        self._compiled = None
        super().remove_edge(u, v)

    def remove_edges_from(self, ebunch):
        self._compiled = None
        super().remove_edges_from(ebunch)

    def set_param(self, node_id, key, val):
        self._compiled = None
        element = self._node[node_id]['data']
        element.set_par(key, val)
        self._node[node_id]['lambda_f'] = element.dxdt_diag()
        self._node[node_id]['lambda_jac'] = element.jac_diag()

    # ---- compilation: networkx views -> flat numpy structures ----
    def _compile(self):
        n = self.number_of_nodes()
        cusp_idx, a, b, c_const = [], [], [], []
        dyn_pos, dyn_funcs = [], []  # position in cusp block, c(t) callable
        other = []  # (idx, dxdt, jac) for non-cusp elements
        for i in range(n):
            coef = self._node[i]['data'].cusp_coefficients()
            if coef is None:
                other.append((i, self._node[i]['lambda_f'], self._node[i]['lambda_jac']))
                continue
            if callable(coef[2]):
                dyn_pos.append(len(cusp_idx));
                dyn_funcs.append(coef[2]);
                c_const.append(0.0)
            else:
                c_const.append(float(coef[2]))
            cusp_idx.append(i);
            a.append(coef[0]);
            b.append(coef[1])

        L = np.zeros((n, n));
        L_off = np.zeros(n)  # L[to, from] = strength
        D = np.zeros((n, n))  # derivative couplings
        generic = []  # other coupling types: python fallback
        for u, v, d in self.edges(data=True):
            cpl = d['data']
            if isinstance(cpl, cusp_derivative_coupling):
                D[v, u] = cpl.strength
            elif type(cpl) is linear_coupling:
                L[v, u] = cpl.strength
                L_off[v] += cpl.strength * cpl._x_0
            else:
                generic.append((u, v, d['lambda_f'], d['lambda_jac'], d['lambda_jac_diag']))

        cusp_idx = np.array(cusp_idx, dtype=int)
        self._compiled = SimpleNamespace(
            n=n, all_cusp=(len(cusp_idx) == n), cusp_idx=cusp_idx,
            a=np.array(a, float), b=np.array(b, float), c_const=np.array(c_const, float),
            dyn_pos=dyn_pos, dyn_funcs=dyn_funcs, other=other,
            L=L, L_off=L_off, has_L=bool(L.any()),
            D=D, has_D=bool(D.any()),
            # sequential f[to] += s*f[from] == one matrix product only without derivative chains
            D_chain=bool((D @ D).any()), generic=generic)
        return self._compiled

    def _derivative_coupling_matrix(self):
        return (self._compiled or self._compile()).D

    def _apply_derivative_couplings(self, f):
        cp = self._compiled or self._compile()
        if cp.D_chain:  # order-dependent: keep the original sequential loop
            for from_id, to_id, edge_data in self.edges(data=True):
                c = edge_data['data']
                if isinstance(c, cusp_derivative_coupling):
                    f[to_id] += c.strength * f[from_id]
            return f
        return f + cp.D @ f  # works for vectors (f) and matrices (jac rows)

    def f(self, t, x):
        cp = self._compiled or self._compile()
        x = np.asarray(x, dtype=float)
        c = cp.c_const.copy()
        for k, fn in zip(cp.dyn_pos, cp.dyn_funcs):
            c[k] = fn(t)
        if cp.all_cusp:
            out = cp.a * x ** 3 + cp.b * x + c
        else:
            out = np.zeros(cp.n)
            xi = x[cp.cusp_idx]
            out[cp.cusp_idx] = cp.a * xi ** 3 + cp.b * xi + c
            for i, fn, _ in cp.other:
                out[i] = fn(t, x[i])
        if cp.has_L:
            out += cp.L @ x - cp.L_off
        for u, v, fn, _, _ in cp.generic:
            out[v] += fn(t, x[u], x[v])
        if cp.has_D:
            out = self._apply_derivative_couplings(out)
        return out

    def jac(self, t, x):
        cp = self._compiled or self._compile()
        x = np.asarray(x, dtype=float)
        J = cp.L.copy()
        xi = x[cp.cusp_idx]
        J[cp.cusp_idx, cp.cusp_idx] = 3 * cp.a * xi ** 2 + cp.b
        for i, _, fj in cp.other:
            J[i, i] = fj(t, x[i])
        for u, v, _, fj, fjd in cp.generic:
            J[v, u] = fj(t, x[u], x[v])
            J[v, v] += fjd(t, x[u], x[v])
        if cp.has_D:
            J = self._apply_derivative_couplings(J)
        return J

def compute_impact_matrix(self):
    n = self.number_of_nodes()
    impact_matrix = [[lambda t, x1, x2: 0 for j in range(n)] for i in range(n)]
    for edge in self.edges.data():
        print(edge[2]['data'].bif_impact())
        impact_matrix[edge[1]][edge[0]]=edge[2]['data'].bif_impact()
        # if self.get_node_types()[edge[1]]=='cusp':
        #     impact_matrix[edge[1]][edge[0]]=edge['data'].dxdt_cpl()
        # elif self.get_node_types()[edge[1]]=='hopf':
        #     impact_matrix[edge[1]][edge[0]]=edge['data']
    return impact_matrix

def get_node_parameters(self, t=0):
    """Returns all parameters of the nodes in a dictionary at time 0 for time dependent variables"""
    node_params = {}
    for node_id, node_data in self.nodes(data=True):
        element = node_data['data']
        par = element.get_par()
        if callable(par['c']):
            par['c'] = par['c'](t)
        node_params[node_id] = par
    return node_params

def get_out_strengths(self):
    """Returns the connection strengths between nodes in a nested dict, format {from_id: {to_id: value}}"""
    connection_strengths = {}
    for from_id, to_id, edge_data in self.edges(data=True):
        coupling = edge_data['data']
        if from_id not in connection_strengths:
            connection_strengths[from_id] = {}
        connection_strengths[from_id][to_id] = coupling.strength
    return connection_strengths

def get_in_strengths(self):
    """Returns the connection strengths between nodes in a nested dict, format {to_id: {from_id: value}}"""
    connection_strengths = {}
    for from_id, to_id, edge_data in self.edges(data=True):
        coupling = edge_data['data']
        if to_id not in connection_strengths:
            connection_strengths[to_id] = {}
        connection_strengths[to_id][from_id] = coupling.strength
    return connection_strengths
