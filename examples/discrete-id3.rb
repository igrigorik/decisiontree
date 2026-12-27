# frozen_string_literal: true

require "decisiontree"

data_dir = File.expand_path("data", __dir__)

# Read training data: line 1 lists the 4 discrete feature names; subsequent lines
# contain the 4 categorical values followed by the target label ("will buy" / "won't buy").
lines = File.readlines(File.join(data_dir, "discrete-training.txt"), chomp: true)
attributes = lines.shift.strip.split(",")

training = lines.map do |line|
  cols = line.strip.split(",")
  cols[0..-2] + [cols.last == "will buy" ? 1 : 0]
end

dec_tree = DecisionTree::ID3Tree.new(attributes, training, 1, :discrete)
dec_tree.train

test_rows = File.readlines(File.join(data_dir, "discrete-test.txt"), chomp: true).map do |line|
  cols = line.strip.split(",")
  cols[0..-2] + [cols.last == "will buy" ? 1 : 0]
end

test_rows.each do |row|
  prediction = dec_tree.predict(row)
  puts "Predict: #{prediction} ... True: #{row.last}"
end
