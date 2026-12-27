# frozen_string_literal: true

require "open3"
require "spec_helper"

RSpec.describe "End-to-end examples, legacy require entrypoint, and v0.5.0 compatibility" do
  let(:examples_data_dir) { File.expand_path("../examples/data", __dir__) }
  let(:lib_dir) { File.expand_path("../lib", __dir__) }

  it "supports `require 'decisiontree/id3_tree'` in a fresh Ruby process and hides internal constants" do
    script = <<~RUBY
      require "decisiontree/id3_tree"
      include DecisionTree
      raise "Missing classes" unless defined?(ID3Tree) && defined?(Ruleset) && defined?(Bagging)
      raise "Leaked Internal" if DecisionTree.constants.include?(:Internal)
      t = ID3Tree.new(["x"], [[1, :a], [2, :b]], :a, :continuous)
      t.train
      print t.predict([1.9])
    RUBY

    out, status = Open3.capture2e(RbConfig.ruby, "-I#{lib_dir}", "-e", script)
    expect(status.success?).to be(true), "Subprocess failed: #{out}"
    expect(out).to eq("b")
  end

  it "trains and achieves 100% test accuracy on bundled discrete-training.txt / discrete-test.txt" do
    lines = File.readlines(File.join(examples_data_dir, "discrete-training.txt"), chomp: true)
    attributes = lines.shift.split(",")
    training = lines.map do |line|
      cols = line.strip.split(",")
      cols[0..-2] + [cols.last == "will buy" ? 1 : 0]
    end

    tree = DecisionTree::ID3Tree.new(attributes, training, 1, :discrete)
    returned_hash = tree.train

    expect(returned_hash).to be_a(Hash)
    expect(returned_hash.keys.first).to be_a(DecisionTree::Node)

    test_rows = File.readlines(File.join(examples_data_dir, "discrete-test.txt"), chomp: true).map do |line|
      cols = line.strip.split(",")
      cols[0..-2] + [cols.last == "will buy" ? 1 : 0]
    end

    test_rows.each do |row|
      expect(tree.predict(row)).to eq(row.last)
    end
  end

  it "trains and achieves 13/13 accuracy on bundled continuous-training.txt / continuous-test.txt" do
    lines = File.readlines(File.join(examples_data_dir, "continuous-training.txt"), chomp: true)
    attributes = lines.shift.strip.chomp(".").split(",")
    training = lines.map do |line|
      cols = line.strip.chomp(".").split(",")
      cols[0..-2].map(&:to_f) + [cols.last == "healthy" ? 1 : 0]
    end

    tree = DecisionTree::ID3Tree.new(attributes, training, 1, :continuous)
    tree.train

    test_rows = File.readlines(File.join(examples_data_dir, "continuous-test.txt"), chomp: true).map do |line|
      cols = line.strip.chomp(".").split(",")
      cols[0..-2].map(&:to_f) + [cols.last == "healthy" ? 1 : 0]
    end

    correct = test_rows.count { |row| tree.predict(row) == row.last }
    expect(correct).to eq(test_rows.length)
  end

  it "produces bit-identical midpoints and predictions to v0.5.0 on simple.rb" do
    attributes = ["Temperature"]
    training = [
      [36.6, "healthy"],
      [37, "sick"],
      [38, "sick"],
      [36.7, "healthy"],
      [40, "sick"],
      [50, "really sick"]
    ]

    dec_tree = DecisionTree::ID3Tree.new(attributes, training, "sick", :continuous)
    dec_tree.train

    expect(dec_tree.predict([36.6, "healthy"])).to eq("healthy")
    expect(dec_tree.predict([36.7])).to eq("healthy")
    expect(dec_tree.predict([37, "sick"])).to eq("sick")
    expect(dec_tree.predict([40])).to eq("sick")
    expect(dec_tree.predict([50])).to eq("really sick")
    # Midpoint compatibility between 36.7 and 37.0 is (36.7 + 37.0) / 2.0 == 36.85:
    expect(dec_tree.predict([36.84])).to eq("healthy")
    expect(dec_tree.predict([36.86])).to eq("sick")
  end
end
