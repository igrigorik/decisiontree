#!/usr/bin/env ruby
# frozen_string_literal: true

require "decisiontree"

attributes = ["Temperature"]
training = [
  [36.6, "healthy"],
  [37,   "sick"],
  [38,   "sick"],
  [36.7, "healthy"],
  [40,   "sick"],
  [50,   "really sick"]
]

dec_tree = DecisionTree::ID3Tree.new(attributes, training, "sick", :continuous)
dec_tree.train

test = [37, "sick"]
decision = dec_tree.predict(test)
puts "Predicted: #{decision} ... True decision: #{test.last}"

# Save Graphviz DOT representation (or pass 'png' if Graphviz `dot` is installed)
dec_tree.graph("tree", "dot")
