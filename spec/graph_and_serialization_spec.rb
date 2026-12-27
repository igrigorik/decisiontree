# frozen_string_literal: true

require "spec_helper"
require "tmpdir"

RSpec.describe "Graphviz DOT rendering, Marshal persistence, and console ergonomics" do
  describe "to_dot and graph" do
    it "emits deterministic, properly escaped DOT for mixed, single-leaf, and untrained trees" do
      untrained = DecisionTree::ID3Tree.new(["a"], [], "fallback", :discrete)
      expect(untrained.trained?).to be(false)
      expect(untrained.to_dot).to include('label="\"fallback\""')

      pure = DecisionTree::ID3Tree.new(["a"], [["x", 'quote"and\slash']], "def", :discrete)
      pure.train
      expect(pure.trained?).to be(true)
      expect(pure.to_dot).to include('quote\"and\\\\slash')

      mixed = DecisionTree::ID3Tree.new(
        ["temp", 'col"name'],
        [
          [36.5, "a\nb", :ok],
          [39.0, "a\nb", :sick],
          [36.5, "c", :other]
        ],
        :ok,
        { :temp => :continuous, 'col"name' => :discrete }
      )
      mixed.train
      dot = mixed.to_dot
      expect(dot).to start_with("digraph DecisionTree {")
      expect(dot).to include('label="col\"name"')
      expect(dot).to include('label="a\nb"')
      expect(dot).to include(">= ")
      expect(dot).to include("< ")
    end

    it "writes .dot files directly and invokes Graphviz safely in argv form without graphr (Issue #28)" do
      tree = DecisionTree::ID3Tree.new(["sun", "rain"], [[1, 0, 1], [0, 1, 0]], 1, :discrete)
      tree.train

      Dir.mktmpdir do |dir|
        base_dot = File.join(dir, "tree_out")
        expect(tree.graph(base_dot, "dot")).to be(true)
        expect(File.read("#{base_dot}.dot")).to eq(tree.to_dot)

        fake_dot = File.join(dir, "fake_dot")
        File.write(fake_dot, <<~RUBY)
          #!#{RbConfig.ruby}
          out_arg = ARGV.find { |a| a.start_with?("-o") }
          abort("missing -o") unless out_arg
          path = out_arg.sub(/\\A-o/, "")
          stdin = $stdin.read
          abort("invalid dot stdin") unless stdin.include?("digraph DecisionTree")
          File.binwrite(path, "FAKE_PNG:" + stdin.lines.first)
        RUBY
        File.chmod(0o755, fake_dot)

        dash_base = File.join(dir, "-tricky_name")
        expect(tree.graph(dash_base, "png", dot_cmd: fake_dot)).to be(true)
        expect(File.binread("#{dash_base}.png")).to start_with("FAKE_PNG:digraph DecisionTree")

        missing_result = nil
        expect do
          missing_result = tree.graph(File.join(dir, "nope"), "png", dot_cmd: File.join(dir, "does_not_exist_dot"))
        end.to output(/Graphviz .* not found/).to_stderr
        expect(missing_result).to be(false)

        expect do
          tree.graph(File.join(dir, "missing_subdir", "out"), "dot")
        end.to raise_error(Errno::ENOENT)

        expect { tree.graph(base_dot, "png; rm -rf /") }.to raise_error(DecisionTree::GraphError)
      end
    end
  end

  describe "Ruby Marshal round-trips and irb #inspect ergonomics" do
    it "losslessly round-trips ID3Tree, Ruleset, and Bagging with rich Ruby types and keeps #inspect compact" do
      attrs = ["cat", "num"]
      data = [
        [1, Rational(1, 3), :int_key],
        [1.0, Rational(1, 3), :flt_key],
        ["1", Rational(1, 3), "str_key"],
        [:"1", Rational(1, 3), nil],
        [true, Rational(2, 3), false],
        [false, Rational(5, 3), true],
        [nil, Rational(99, 10), Rational(85, 2)]
      ]
      tree = DecisionTree::ID3Tree.new(
        attrs,
        data,
        nil,
        { cat: :discrete, num: :continuous },
        criterion: :gain_ratio,
        max_depth: 5
      )
      tree.train

      restored = Marshal.load(Marshal.dump(tree))
      expect(restored.criterion).to eq(:gain_ratio)
      expect(restored.max_depth).to eq(5)
      expect(restored.inspect).to eq('#<DecisionTree::ID3Tree attributes=["cat", "num"] criterion=:gain_ratio trained=true>')

      data.each do |cat_val, num_val, expected_label|
        expect(restored.predict([cat_val, num_val])).to eql(expected_label)
        expect(restored.predict_proba([cat_val, num_val])).to eq(tree.predict_proba([cat_val, num_val]))
      end

      rs = DecisionTree::Ruleset.new(attrs, data, nil, { cat: :discrete, num: :continuous }, random: Random.new(11))
      expect(rs.trained?).to be(false)
      rs.train
      expect(rs.trained?).to be(true)
      expect(rs.inspect).to include("trained=true")
      expect(rs.rules.first.inspect).to start_with("#<DecisionTree::Rule ")

      rs_restored = Marshal.load(Marshal.dump(rs))
      expect(rs_restored.predict([1, Rational(1, 3)])).to eq(rs.predict([1, Rational(1, 3)]))

      bag = DecisionTree::Bagging.new(attrs, data, nil, { cat: :discrete, num: :continuous }, n_estimators: 4, random: Random.new(22))
      expect(bag.trained?).to be(false)
      bag.train
      expect(bag.trained?).to be(true)
      expect(bag.inspect).to include("estimators=4/4", "trained=true")

      bag_restored = Marshal.load(Marshal.dump(bag))
      expect(bag_restored.predict([false, Rational(5, 3)])).to eq(bag.predict([false, Rational(5, 3)]))
      expect(bag_restored.predict_proba([false, Rational(5, 3)])).to eq(bag.predict_proba([false, Rational(5, 3)]))
    end
  end
end
