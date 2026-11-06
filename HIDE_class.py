##########################################################
#
# HIDE - Hierarchical deconvolution with a fixed
# three-level cell type hierarchy (major -> minor -> sub)
#
##########################################################

import pickle

import numpy as np
import pandas as pd
from scipy.stats import linregress, pearsonr
from deconomix.methods import DTD
from deconomix.utils import calculate_estimated_composition

from HIDE_utils import estimate_nmae, merge_celltypes
from HIDE_dataloader import disco_read_metadata

LEVELS = ('major', 'minor', 'sub')


# %% ####################################################################################
# Helper functions

def normalize(df):
    """Scale every column to sum 1."""
    return df / df.sum(axis=0)


def aggregate_profiles(X, groups, counts):
    """Count-weighted mean profile per group (genes x groups)."""
    profiles = {}
    for name, members in groups.items():
        total = 0
        profile = pd.Series(0, index=X.index)
        for member in members:
            profile += counts[member] * X[member]
            total += counts[member]
        profiles[name] = (profile / total).to_numpy()
    return pd.DataFrame(profiles, index=X.index)


def aggregate_composition(C, groups):
    """Sum the proportions of all members per group (groups x samples)."""
    return pd.DataFrame([C.loc[members].sum().rename(name) for name, members in groups.items()])


def subtract_others(Y, X_parent, C_parent, node):
    """Remove the expression of all parent-level types except `node` from the bulks."""
    Y_other = X_parent[X_parent.columns.difference([node])] @ C_parent.loc[C_parent.index.difference([node])]
    Y_other.columns = Y.columns
    return (Y - Y_other).clip(lower=0)


def estimate_major(Y, X, gamma, linreg=None):
    """
    Estimate the major composition, normalized per sample.
    With `linreg`, the linear correction is applied afterwards and the result is clipped and renormalized.
    """
    C_est = normalize(calculate_estimated_composition(X, Y, gamma))
    if linreg is not None:
        C_est = normalize(HIDEModel.adjustToLinReg(C_est, linreg).clip(lower=0))
    return C_est


def scale_to_parent(C, share, empty):
    """Scale the child estimates of every sample to the parent's proportion (empty samples -> 0)."""
    C.loc[:, empty] = 0.0
    xi = np.nan_to_num(share / C.sum(axis=0).to_numpy())
    return pd.DataFrame(xi * C.to_numpy(), index=C.index, columns=C.columns)


def estimate_children(Y, node, C_parent, X_parent, X, gamma, linreg=None):
    """
    Estimate the composition of the children of `node`, scaled to the parent's proportion.
    With `linreg`, the linear correction is applied afterwards and the result is clipped and rescaled.
    Returns the estimated composition and the reduced bulks.
    """
    Y_reduced = subtract_others(Y, X_parent, C_parent, node)

    # Bulks without any remaining signal get a tiny uniform profile and are set to zero afterwards
    empty = (Y_reduced.sum(axis=0) == 0).to_numpy()
    if empty.any():
        Y_reduced.loc[:, empty] = 0.0001 / Y_reduced.shape[0]

    C_est = calculate_estimated_composition(X, Y_reduced, gamma)
    if len(C_parent.columns) != len(C_est.columns):
        raise ValueError("Number of samples in C_parent and C_est differ")
    C_est.columns = C_parent.columns

    share = C_parent.loc[node].to_numpy()
    C_est = scale_to_parent(C_est, share, empty)
    if linreg is not None:
        C_est = scale_to_parent(HIDEModel.adjustToLinReg(C_est, linreg).clip(lower=0), share, empty)
    return C_est, Y_reduced


def assemble_level(C_parent, children):
    """Replace every parent row that has a child estimate by the child rows."""
    parts = [children[name] if name in children else C_parent.loc[[name]] for name in C_parent.index]
    C = pd.concat(parts)
    C.columns = C_parent.columns
    return C


def pearson_per_type(C_true, C_est):
    """Pearson correlation per cell type (NaN -> 0)."""
    corr = {ct: pearsonr(C_true.loc[ct], C_est.loc[ct])[0] for ct in C_est.index}
    return pd.Series(corr, dtype=float).fillna(0)


def run_dtd(X, Y, C, iterations):
    """Train DTD and return the gene weights gamma."""
    model = DTD(X, Y, C)
    model.run(iterations=iterations)
    return model.gamma


# %% ####################################################################################
class HIDEModel:
    """
    Hierarchical cell type deconvolution with a fixed three-level hierarchy
    (major -> minor -> sub).

    Parameters
    ----------
    subtypes_dict : dict
        {major: {minor: [sub, ...]}}
    count_celltypes : dict
        Cell counts per sub type, used to weight the aggregated reference profiles
    iterations_dtd : int, default=500
        Number of DTD iterations per level
    verbose : bool, default=True
        Whether to print progress information
    """

    def __init__(self, subtypes_dict, count_celltypes, iterations_dtd=500, verbose=True):
        self.subtypes_dict = subtypes_dict
        self.count_celltypes = count_celltypes
        self.iterations_dtd = iterations_dtd
        self.verbose = verbose

        self.is_trained = False
        self.model_parameters = None
        self.subtype_to_parent = {}

        self.validate_hierarchy()

    def log(self, msg):
        if self.verbose:
            print(msg)

    def validate_hierarchy(self):
        """Check that subtypes_dict has the structure {major: {minor: [sub, ...]}}."""
        if not isinstance(self.subtypes_dict, dict):
            raise ValueError("subtypes_dict must be a dictionary")

        for major, minors in self.subtypes_dict.items():
            if not isinstance(minors, dict):
                raise ValueError(f"Subtypes for '{major}' must be a dictionary, got {type(minors)}")
            for minor, subs in minors.items():
                if not isinstance(subs, (list, set)):
                    raise ValueError(f"Sub-subtypes for '{major}' -> '{minor}' must be a list or set, got {type(subs)}")

        n_minor = sum(len(minors) for minors in self.subtypes_dict.values())
        self.log(f"✓ Hierarchy validated: {len(self.subtypes_dict)} major, {n_minor} minor cell types")

    def drop_missing(self, X):
        """Remove sub types without reference profile (and minor/major types that become empty)."""
        for major in list(self.subtypes_dict):
            minors = self.subtypes_dict[major]
            for minor in list(minors):
                for sub in [s for s in minors[minor] if s not in X.columns]:
                    print(f"!!! WARNING: {sub} not included in reference profile, dropping it !!!")
                    minors[minor].remove(sub)
                if not minors[minor]:
                    del minors[minor]
            if not minors:
                del self.subtypes_dict[major]


    def train(self, C_train, Y_train, X_ref):
        """
        Train the model.

        Parameters
        ----------
        C_train : pd.DataFrame
            Training compositions on the sub level (cell types x samples)
        Y_train : pd.DataFrame
            Training bulks (genes x samples)
        X_ref : pd.DataFrame
            Reference profiles on the sub level (genes x cell types)

        Returns
        -------
        self : HIDEModel
        """
        self.log("=" * 50 + "\n      Training HIDE Model\n" + "=" * 50)
        self.log(f"-> Number of genes: {len(X_ref.index.unique())}")

        X = normalize(X_ref.reindex(C_train.index.values, axis=1))
        Y = normalize(Y_train)
        C = normalize(C_train)

        self.drop_missing(X)
        minor_groups = {minor: subs for minors in self.subtypes_dict.values() for minor, subs in minors.items()}
        major_groups = {major: list(minors) for major, minors in self.subtypes_dict.items()}
        minor_counts = {minor: sum(self.count_celltypes[s] for s in subs) for minor, subs in minor_groups.items()}

        X_minor = aggregate_profiles(X, minor_groups, self.count_celltypes)
        C_minor = aggregate_composition(C, minor_groups)

        self.model_parameters = {'major': None, 'minor': {}, 'sub': {}}
        self.subtype_to_parent = {}

        # Major level
        self.log("-> Fitting major cell types")
        X_major = normalize(aggregate_profiles(X_minor, major_groups, minor_counts))
        C_major = normalize(aggregate_composition(C_minor, major_groups)).fillna(0)
        gamma = run_dtd(X_major, Y, C_major, self.iterations_dtd)
        linreg = self.linReg(C_major, estimate_major(Y, X_major, gamma))
        self.model_parameters['major'] = {'gamma': gamma, 'X_ref': X_major, 'LinReg': linreg}

        # Corrected estimate exactly as in predict(); passed on to the lower levels
        C_major_est = estimate_major(Y, X_major, gamma, linreg)

        # Minor and sub level
        for major, minors in major_groups.items():
            if len(minors) <= 1:
                self.log(f"-> No minor types of {major}")
                continue

            self.log(f"-> Fitting minor types of {major}")
            C_children = C_minor.loc[minors]
            minor_params, C_minor_est, Y_minor = self.fit_child(major, X_minor[minors], C_children, Y,
                                                                X_major, C_major_est, C_major)
            self.model_parameters['minor'][major] = minor_params
            for minor in minors:
                self.subtype_to_parent[minor] = major

            for minor in minors:
                subs = self.subtypes_dict[major][minor]
                if len(subs) <= 1:
                    self.log(f"   -> No sub types of {minor}")
                    continue

                self.log(f"   -> Fitting sub types of {minor}")
                sub_params, _, _ = self.fit_child(minor, X[subs], C.loc[subs], Y_minor,
                                                  minor_params['X_ref'], C_minor_est, C_children)
                self.model_parameters['sub'][minor] = sub_params

        self.is_trained = True
        self.log("=" * 50 + "\n      Training Complete\n" + "=" * 50)
        return self

    def fit_child(self, node, X_children, C_children, Y, X_parent, C_parent_est, C_parent_true):

        X = normalize(X_children)

        # DTD training data: reduced bulks scaled to the true parent proportion;
        # bulks without any remaining signal are skipped
        Y_reduced = subtract_others(Y, X_parent, C_parent_est, node)
        total = Y_reduced.sum(axis=0)
        keep = (total > 0).to_numpy()
        if not keep.all():
            self.log(f"   -> {node}: {(~keep).sum()} bulks without remaining signal skipped for DTD")
        share_true = C_parent_true.loc[node].to_numpy()[keep]
        Y_dtd = share_true * Y_reduced.iloc[:, keep] / total[keep]

        gamma = run_dtd(X, Y_dtd, C_children.iloc[:, keep], self.iterations_dtd)
        linreg = self.linReg(C_children, estimate_children(Y, node, C_parent_est, X_parent, X, gamma)[0])

        # Corrected estimate exactly as in predict(); passed on to the lower level
        C_est, Y_next = estimate_children(Y, node, C_parent_est, X_parent, X, gamma, linreg)
        return {'gamma': gamma, 'X_ref': X, 'LinReg': linreg}, C_est, Y_next


    def predict(self, Y_new):
        """
        Predict cell type compositions.

        Parameters
        ----------
        Y_new : pd.DataFrame
            Bulks (genes x samples), normalized internally

        Returns
        -------
        predictions : dict
            'major', 'minor' and 'sub' compositions (cell types x samples)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions. Call train() first.")

        p = self.model_parameters
        Y = normalize(Y_new)

        major = p['major']
        C_major = estimate_major(Y, major['X_ref'], major['gamma'], major['LinReg'])

        # Minor level; keep the bulks without the other major types for the sub level
        minor, Y_minor = {}, {}
        for name, prm in p['minor'].items():
            minor[name], Y_minor[name] = estimate_children(Y, name, C_major, major['X_ref'],
                                                              prm['X_ref'], prm['gamma'], prm['LinReg'])

        # Sub level: as in training, start from the reduced bulks of the parent major type
        sub = {}
        for name, prm in p['sub'].items():
            parent = self.subtype_to_parent.get(name)
            if parent in minor:
                sub[name] = estimate_children(Y_minor[parent], name, minor[parent], p['minor'][parent]['X_ref'],
                                              prm['X_ref'], prm['gamma'], prm['LinReg'])[0]

        C_minor = assemble_level(C_major, minor)
        C_sub = assemble_level(C_minor, sub)
        return {'major': C_major, 'minor': C_minor, 'sub': C_sub}

    def evaluate(self, C_true, Y):
        """
        Compare predict(Y) with the true compositions on all levels.

        Parameters
        ----------
        C_true : pd.DataFrame
            True compositions on the sub level (cell types x samples)
        Y : pd.DataFrame
            Bulks (genes x samples)

        Returns
        -------
        metrics : pd.DataFrame
            Columns 'Correlation' and 'NMAE'; index '<level>_<celltype>'.
            Minor and sub level contain only cell types with their own model.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first.")
        if C_true.shape[1] != Y.shape[1]:
            raise ValueError("C_true and Y must contain the same number of samples")

        C = normalize(C_true)
        pred = self.predict(Y)

        h = self.subtypes_dict
        truth = {
            'major': aggregate_composition(C, {major: [s for subs in minors.values() for s in subs]
                                               for major, minors in h.items()}),
            'minor': aggregate_composition(C, {minor: subs for minors in h.values() for minor, subs in minors.items()}),
            'sub': C,
        }
        p = self.model_parameters
        rows = {
            'major': list(pred['major'].index),
            'minor': [ct for prm in p['minor'].values() for ct in prm['X_ref'].columns],
            'sub': [ct for prm in p['sub'].values() for ct in prm['X_ref'].columns],
        }

        frames = []
        for level in LEVELS:
            t = truth[level].loc[rows[level]]
            e = pred[level].loc[rows[level]]
            metrics = pd.DataFrame({'Correlation': pearson_per_type(t, e), 'NMAE': estimate_nmae(t, e)})
            frames.append(metrics.add_prefix(f'{level}_', axis=0))
        return pd.concat(frames)

    # ---------------------------------------------------------------------------------
    # Construction, saving and loading

    @classmethod
    def from_hierarchy_file(cls, hierarchy_file_path, X_ref, iterations_dtd=500, verbose=True):
        """
        Create a HIDE model from a hierarchy CSV with the columns
        'celltype_major', 'celltype_minor' and 'celltype_sub'.
        Only sub types present in X_ref are kept; all cell counts are set to 1.
        """
        if verbose:
            print(f"-> Loading cell hierarchy from: {hierarchy_file_path}")

        try:
            meta_major = disco_read_metadata(hierarchy_file_path, 'celltype_major', 'celltype_minor')
            meta_minor = disco_read_metadata(hierarchy_file_path, 'celltype_minor', 'celltype_sub')
            majors = meta_major['main_celltypes']
            hierarchy = merge_celltypes(meta_major['sub_celltypes'], meta_minor['sub_celltypes'])
        except Exception as e:
            raise ValueError(f"Failed to load hierarchy file '{hierarchy_file_path}': {e}")

        # Keep only sub types with a reference profile
        n_before = sum(len(subs) for minors in hierarchy.values() for subs in minors.values())
        filtered = {}
        for major in majors:
            minors = {minor: [s for s in subs if s in X_ref.columns]
                      for minor, subs in hierarchy.get(major, {}).items()}
            minors = {minor: subs for minor, subs in minors.items() if subs}
            if minors:
                filtered[major] = minors
        n_after = sum(len(subs) for minors in filtered.values() for subs in minors.values())

        if verbose:
            print(f"-> {len(filtered)} major cell types: {', '.join(map(str, filtered))}")
            print(f"-> Sub cell types found in reference matrix: {n_after} of {n_before}")

        count_celltypes = {ct: 1 for ct in X_ref.columns.unique()}

        return cls(subtypes_dict=filtered, count_celltypes=count_celltypes,
                   iterations_dtd=iterations_dtd, verbose=verbose)

    def update_cell_counts(self, count_celltypes):

        self.count_celltypes.update(count_celltypes)
        self.log(f"-> Cell type counts updated ({len(count_celltypes)} entries)")

    def save_model(self, filepath):

        if not self.is_trained:
            raise ValueError("Model must be trained before saving.")

        model_data = {
            'subtypes_dict': self.subtypes_dict,
            'count_celltypes': self.count_celltypes,
            'iterations_dtd': self.iterations_dtd,
            'model_parameters': self.model_parameters,
            'subtype_to_parent': self.subtype_to_parent,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        self.log(f"Model saved to {filepath}")

    @classmethod
    def load_model(cls, filepath, verbose=True):
        """Load a trained model saved with save_model()."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        model = cls(subtypes_dict=model_data['subtypes_dict'],
                    count_celltypes=model_data['count_celltypes'],
                    iterations_dtd=model_data['iterations_dtd'],
                    verbose=verbose)
        model.model_parameters = model_data['model_parameters']
        model.subtype_to_parent = model_data.get('subtype_to_parent', {})
        model.is_trained = True

        model.log(f"Model loaded from {filepath}")
        return model


    @staticmethod
    def linReg(C_true, C_est):
        """Fit C_true = slope * C_est + intercept per cell type."""
        celltypes = C_true.index.unique()
        linReg_results = pd.DataFrame(index=celltypes, columns=['slope', 'intercept', 'p'])

        for celltype in celltypes:
            try:
                slope, intercept, _, p, _ = linregress(C_est.loc[celltype, :], C_true.loc[celltype, :])
            except Exception:
                print(f"-> Warning: {celltype} proportions were constant")
                slope, intercept, p = 1, 0, 0

            linReg_results.loc[celltype, 'slope'] = slope
            linReg_results.loc[celltype, 'intercept'] = intercept
            linReg_results.loc[celltype, 'p'] = p

        return linReg_results

    @staticmethod
    def adjustToLinReg(C_est, linReg_results):
        """Apply the linear correction from linReg() (modifies C_est in place)."""
        for celltype in linReg_results.index.unique():
            C_est.loc[celltype] = linReg_results.loc[celltype, 'slope'] * C_est.loc[celltype] + linReg_results.loc[celltype, 'intercept']
        return C_est
