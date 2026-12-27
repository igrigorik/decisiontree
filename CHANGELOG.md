# Changelog

## 0.6.0 (2026-12-27)

### Highlights & New Features
- **Iterative, YJIT-friendly core engine:** Replaced recursive `O(N^2)` split search with a stack-safe iterative engine, precomputed `n * log2(n)` lookup table, sparse `O(N)` categorical counting, `O(N log N)` sorted continuous sweeps with `O(1)` incremental updates (~30x–360x faster training), and zero-allocation prediction (~18.8M predictions/sec under YJIT).
- **Selectable split criteria:** Added C4.5 Gain Ratio (`criterion: :gain_ratio`, with Quinlan's above-average Information Gain filter) and CART Gini Impurity (`criterion: :gini`) alongside classic ID3 Information Gain (`criterion: :entropy`, default).
- **Column type inference & regularization:** Added `type = :auto` automatic `:continuous` / `:discrete` detection, plus `max_depth:` and `min_samples_leaf:` pre-pruning options on `ID3Tree`, `Ruleset`, and `Bagging`.
- **Leaf & ensemble probabilities:** Added `#predict_proba(test)` on `ID3Tree` and `Bagging`, returning empirical class probability hashes summing to `1.0`.
- **Zero-dependency Graphviz export:** Added `#to_dot` and reimplemented `#graph` directly via Graphviz `dot` (`Open3.capture2e`), dropping the unmaintained `graphr` gem (#28).
- **Console & model ergonomics:** Added `#trained?` and compact `#inspect` on `ID3Tree`, `Rule`, `Ruleset` (`RuleSet` alias), and `Bagging`, plus root MIT `LICENSE` (#44) and GitHub Actions CI across Ruby 3.1–4.0.

### Bug Fixes
- **Fixed broken unreleased `master` entropy/discrete calculations (#33):** Replaced erroneous `inject(0, :+) { ... }` calls with exact lookup-backed entropy and Gini evaluators.
- **Preserved sample multiplicities during training:** Removed pre-training feature-vector deduplication that collapsed repeated observations to weight `1` and distorted class priors, entropy, and continuous thresholds.
- **Fixed single-leaf, pure, empty, and conflicting-label datasets (#14, #46):** Eliminated Ruby 1.8 `#to_a` crashes on scalar leaves and supported `nil` and `false` target labels cleanly across trees, rules, and ensembles.
- **Fixed infinite recursion & stack overflows (#19, #21):** Enforced strict child-partition progress (`>= 2` non-empty children meeting `min_samples_leaf`), fixed discrete column tracking when attribute values match attribute names (#13), and made midpoints safe across adjacent IEEE-754 floats, integers `> 2^53`, and extreme floats near `±Float::MAX`.
- **Fixed unseen discrete value fallback:** `#predict` now returns `@default` (instead of `nil`) whenever an input carries an unseen discrete category.
- **Fixed mixed discrete/continuous `Ruleset` & true bootstrap `Bagging`:** Discrete nodes in mixed trees now set `Node#threshold = nil` so `Rule` evaluates categorical premises accurately; `Bagging` now performs true bootstrap sampling with replacement (`n_estimators:`, `random:`), prunes strictly on disjoint out-of-bag (OOB) rows, and no longer prints progress lines to `$stdout`.

### Breaking / Upgrade Notes from 0.5.0
- **Minimum Ruby version:** Ruby `>= 3.1` (zero runtime gem dependencies).
- **Global monkey-patches removed:** `Array#entropy`, `Array#classification`, `Object#save_to_file`, and `Object.load_from_file` are no longer defined, and internal `ID3Tree` split helpers (`#id3_train`, `#id3_continuous`, `#id3_discrete`, `#fitness_for`) were removed. Use standard `Marshal.dump` / `Marshal.load` directly on trusted model files.
- **Snapshot `#train` return & `eql?` discrete matching:** `ID3Tree#train` still returns the `{ DecisionTree::Node => { branch => ... } }` Hash layout as a snapshot; discrete categories match consistently via Hash `eql?` (`1` and `1.0` are distinct discrete keys).

## 0.5.0 (2014-09-19)
- Added mixed discrete and continuous attribute support per tree, Graphviz file-type argument support, and documentation updates.
