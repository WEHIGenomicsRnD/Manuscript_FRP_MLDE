# Repository Improvements Roadmap

This document outlines non-critical improvements and enhancements for the Manuscript FRP MLDE repository. Items are organized by priority.

## HIGH Priority

These are essential for long-term repository maintenance and collaboration.

### 1. LICENSE File
- **Status**: Missing
- **Action**: Create `LICENSE` file at repository root
- **Details**: Currently README references `See LICENSE file for details` but no LICENSE exists
- **Priority**: HIGH - Required for proper open-source distribution
- **Options**:
  - MIT License (recommended for academic work)
  - Apache 2.0
  - Proprietary with access restrictions
  - Check with authors for preference

## MEDIUM Priority

These improve code quality and robustness.

### 2. Remove Hardcoded Font Sizes
- **Status**: Deferred (keep in analysis notebooks)
- **Files**:
  - `notebooks/mlde_rounds/round*/rnd*_BO.ipynb`
  - `notebooks/experiments/cfps/*/rnd*_visualise_results.ipynb`
- **Action**: Remove `fontsize=*` parameters from plotting calls
- **Details**: Global `set_global_plot_style()` should handle all font sizing
- **Priority**: MEDIUM - Improves maintainability
- **Note**: Currently preserved for backwards compatibility

### 3. Expand Test Suite
- **Status**: Basic mutation parsing tests exist
- **Action**: Add tests for:
  - Data loading functions (`load_wet_lab_data`, `load_embeddings`)
  - PCA fitting and transformation
  - Model training (GP, Ridge, Lasso, RF)
  - Diversity metrics computation
  - Cross-validation logic
- **Priority**: MEDIUM - Improves confidence in workflows

## Completed Items ✅

The following critical improvements have been completed:

- ✅ Fixed README.md markdown syntax (line 40)
- ✅ Removed TODO section from README (lines 77-78)
- ✅ Updated license reference in README (line 85)
- ✅ Fixed ESM3 embedding script bug (line 193-200, capture return value)
- ✅ Standardized plot styling in 10 notebooks (added `set_global_plot_style()`)
- ✅ Standardized paths in 10 notebooks (using `pathlib.Path`)
- ✅ Created comprehensive test suite (`tests/test_mutation_parsing.py`, 27 tests)
- ✅ Created this roadmap document

---

## Notes

- This roadmap was generated during a critical fixes pass
- See commit history for completed items
- Reach out to maintainers for guidance on LICENSE and CITATION.cff choices
- Some improvements (e.g., removing font sizes) are deferred to avoid breaking existing notebooks during this pass
