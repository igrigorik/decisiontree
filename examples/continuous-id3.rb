# frozen_string_literal: true

require "decisiontree"

data_dir = File.expand_path("data", __dir__)

# Read training data: line 1 lists the 16 continuous feature names; subsequent lines
# contain the 16 numeric measurements followed by the target diagnosis ('healthy' or 'colic').
lines = File.readlines(File.join(data_dir, "continuous-training.txt"), chomp: true)
attributes = lines.shift.strip.chomp(".").split(",")

training = lines.map do |line|
  cols = line.strip.chomp(".").split(",")
  cols[0..-2].map(&:to_f) + [cols.last == "healthy" ? 1 : 0]
end

dec_tree = DecisionTree::ID3Tree.new(attributes, training, 1, :continuous)
dec_tree.train

test_rows = File.readlines(File.join(data_dir, "continuous-test.txt"), chomp: true).map do |line|
  cols = line.strip.chomp(".").split(",")
  cols[0..-2].map(&:to_f) + [cols.last == "healthy" ? 1 : 0]
end

test_rows.each do |row|
  prediction = dec_tree.predict(row)
  puts "Predict: #{prediction} ... True: #{row.last}"
end
