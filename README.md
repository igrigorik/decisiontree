# Decision Tree

Zero-dependency pure-Ruby decision tree learning, C4.5-style rule post-pruning, and bootstrap bagging for discrete, continuous, and mixed datasets.

## Features

- **Discrete, continuous, and mixed feature schemas** — categorical multi-way splits, numeric binary threshold splits (`<` / `>=`), per-column type maps, or `:auto` column type inference.
- **Selectable split criteria** — Information Gain (`:entropy`, ID3 default), Gain Ratio (`:gain_ratio`, C4.5), and Gini Impurity (`:gini`, CART).
- **Pre-pruning & class probabilities** — `max_depth` and `min_samples_leaf` regularization plus empirical leaf class distributions via `#predict_proba`.
- **Rule post-pruning & Bootstrap Bagging** — `DecisionTree::Ruleset` (`RuleSet`) converts trees into ordered `IF ... THEN` rules pruned on disjoint holdout data; `DecisionTree::Bagging` trains bootstrap ensembles pruned on out-of-bag (OOB) examples.
- **Zero-gem Graphviz export** — `#to_dot` emits Graphviz DOT source directly, and `#graph` renders PNG/SVG/PDF files via system `dot`.
- **Fast & stack-safe** — iterative build and zero-allocation prediction loops handle deeply skewed trees without `SystemStackError`.

[Original blog post with background & walkthrough](https://www.igvita.com/2007/04/16/decision-tree-learning-in-ruby/)

## Installation

```ruby
gem 'decisiontree', '~> 0.6.0'
```

Requires Ruby 3.1+ with zero runtime gem dependencies. Install [Graphviz](https://graphviz.org/) (`brew install graphviz` / `apt install graphviz`) only if you want `#graph` to render PNG/SVG/PDF files directly; `#to_dot` works everywhere.

## Quick Start

### Continuous Attributes

```ruby
require 'decisiontree'

attributes = ['Temperature']
training = [
  [36.6, 'healthy'],
  [37,   'sick'],
  [38,   'sick'],
  [36.7, 'healthy'],
  [40,   'sick'],
  [50,   'really sick']
]

dec_tree = DecisionTree::ID3Tree.new(attributes, training, 'sick', :continuous)
dec_tree.train

test = [37, 'sick']
puts "Predicted: #{dec_tree.predict(test)} ... True: #{test.last}"
# => Predicted: sick ... True: sick

puts dec_tree.predict_proba([37])
# => {"sick" => 1.0}
```

### Mixed Discrete & Continuous Attributes

Pass a per-attribute type Hash as the 4th argument (or pass `:auto` to infer `:continuous` for numeric columns and `:discrete` otherwise):

```ruby
labels = ['hunger', 'color']
training = [
  [8, 'red',  'angry'],
  [6, 'red',  'angry'],
  [7, 'red',  'angry'],
  [7, 'blue', 'not angry'],
  [2, 'red',  'not angry'],
  [3, 'blue', 'not angry'],
  [2, 'blue', 'not angry'],
  [1, 'red',  'not angry']
]

dec_tree = DecisionTree::ID3Tree.new(labels, training, 'not angry', color: :discrete, hunger: :continuous)
dec_tree.train

puts dec_tree.predict([7, 'red'])   # => "angry"
puts dec_tree.predict([2, 'blue'])  # => "not angry"
puts dec_tree.predict([7, 'green']) # => "not angry" (unseen discrete value returns default)
```

## Choosing a Split Criterion & Regularization

Pass options as a 5th Hash argument to `ID3Tree.new`, `Ruleset.new`, or `Bagging.new`:

```ruby
tree = DecisionTree::ID3Tree.new(
  labels,
  training,
  'not angry',
  { color: :discrete, hunger: :continuous },
  criterion: :gain_ratio,
  max_depth: 6,
  min_samples_leaf: 3
)
tree.train
```

| Criterion | Formula | When to use |
|---|---|---|
| `:entropy` *(default)* | Shannon Information Gain $IG = H(S) - \sum \frac{\lvert S_v \rvert}{\lvert S \rvert} H(S_v)$ | Classic ID3 behavior; well-suited when categorical features have modest, comparable cardinality. |
| `:gain_ratio` | C4.5 Gain Ratio $IG / SI$ (among candidates with above-average $IG$) | **Recommended when categorical columns vary widely in cardinality** (e.g. zip codes, IDs, user handles), preventing high-branching columns from dominating purely by fragmenting rows. |
| `:gini` | CART Gini Impurity Decrease $\Delta G = G(S) - \sum \frac{\lvert S_v \rvert}{\lvert S \rvert} G(S_v)$ | Slightly faster arithmetic (no logarithms) and favors isolating the single most frequent class in one branch. |

Regularization options:
- `max_depth:` (`Integer >= 1` or `nil`, default `nil`) — caps root-to-leaf split depth.
- `min_samples_leaf:` (`Integer >= 1`, default `1`) — requires every child branch of a candidate split to retain at least `N` training examples.

## Rulesets & Bootstrap Bagging

`Ruleset` (`RuleSet`) splits data 67% / 33%, trains a tree, converts root-to-leaf paths into `Rule`s, and prunes trailing premises against the holdout split. `Bagging` trains an ensemble of bootstrap-sampled `Ruleset`s (default `n_estimators: 10`), pruning each learner strictly on its out-of-bag (OOB) rows:

```ruby
ruleset = DecisionTree::Ruleset.new(labels, training, 'not angry', { color: :discrete, hunger: :continuous }, random: Random.new(42))
ruleset.train
prediction, laplace_accuracy = ruleset.predict([7, 'red'])

bag = DecisionTree::Bagging.new(labels, training, 'not angry', { color: :discrete, hunger: :continuous }, n_estimators: 15, random: Random.new(42))
bag.train
winner, confidence = bag.predict([7, 'red'])
probs = bag.predict_proba([7, 'red'])
```

## Visualization & Persistence

```ruby
# Emit Graphviz DOT string (zero external dependencies)
dot_source = dec_tree.to_dot

# Write tree.dot directly, or render tree.png / tree.svg via Graphviz `dot` CLI
dec_tree.graph('tree', 'dot')
dec_tree.graph('tree', 'png')

# Standard Ruby persistence (only Marshal.load trusted inputs)
bytes = Marshal.dump(dec_tree)
restored = Marshal.load(bytes)
```

## Upgrading from 0.5.0 to 0.6.0

- **Core API preserved:** `DecisionTree::ID3Tree`, `DecisionTree::Node`, `DecisionTree::Rule`, `DecisionTree::Ruleset` (`RuleSet`), and `DecisionTree::Bagging` keep their `0.5.0` constructors, `#train`, `#predict`, `#ruleset`, `#build_rules`, and `#graph` signatures (including `require 'decisiontree/id3_tree'`).
- **Global monkey-patches & internal helpers removed:** `decisiontree` no longer patches `Array#entropy`, `Array#classification`, `Object#save_to_file`, or `Object.load_from_file`, and removes internal `ID3Tree` split methods (`#id3_train`, `#id3_continuous`, `#id3_discrete`, `#fitness_for`). Use Ruby's standard `Marshal.dump` / `Marshal.load` directly when persisting trusted models.
- **Snapshot `#train` return & `eql?` discrete matching:** `#train` still returns the `{ DecisionTree::Node => { branch => ... } }` Hash representation, now as an exported snapshot rather than the live internal prediction structure. Discrete values match via Hash `eql?` consistently across trees and rules (`1` and `1.0` are distinct discrete keys).
- **`graphr` dependency removed:** `#graph` renders directly through Graphviz `dot` (returning `true` on success or `false` when `dot` is not installed), and `#to_dot` emits DOT source with zero external dependencies.
- **Statistical bugfixes:** Duplicate training rows now preserve their sample frequency instead of collapsing to weight `1` prior to fitting; unseen discrete values reliably return `default`; `Bagging` performs true bootstrap sampling with disjoint OOB pruning.

## License

The [MIT License](LICENSE) - Copyright (c) 2006-present Ilya Grigorik
