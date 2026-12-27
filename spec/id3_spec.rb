# frozen_string_literal: true

require "spec_helper"

RSpec.describe DecisionTree::ID3Tree do
  describe "v0.5.0 baseline examples and specs" do
    it "learns simple discrete binary cases" do
      labels = ["sun", "rain"]
      data = [
        [1, 0, 1],
        [0, 1, 0]
      ]
      tree = described_class.new(labels, data, 1, :discrete)
      returned = tree.train

      expect(returned).to be_a(Hash)
      expect(returned.keys.first).to be_a(DecisionTree::Node)
      expect(tree.predict([1, 0])).to eq(1)
      expect(tree.predict([0, 1])).to eq(0)
      # Trailing true label on test vector (used throughout README and examples/*)
      expect(tree.predict([1, 0, 999])).to eq(1)
    end

    it "learns string discrete attributes" do
      labels = ["hungry", "color"]
      data = [
        ["yes", "red", "angry"],
        ["no", "blue", "not angry"],
        ["yes", "blue", "not angry"],
        ["no", "red", "not angry"]
      ]
      tree = described_class.new(labels, data, "not angry", :discrete)
      tree.train

      expect(tree.predict(["yes", "red"])).to eq("angry")
      expect(tree.predict(["no", "red"])).to eq("not angry")
      expect(tree.predict(["yes", "blue"])).to eq("not angry")
      expect(tree.predict(["no", "blue"])).to eq("not angry")
    end

    it "learns continuous attributes" do
      labels = ["hunger", "happiness"]
      data = [
        [8, 7, "angry"],
        [6, 7, "angry"],
        [7, 9, "angry"],
        [7, 1, "not angry"],
        [2, 9, "not angry"],
        [3, 2, "not angry"],
        [2, 3, "not angry"],
        [1, 4, "not angry"]
      ]
      tree = described_class.new(labels, data, "not angry", :continuous)
      tree.train

      expect(tree.predict([7, 7])).to eq("angry")
      expect(tree.predict([2, 3])).to eq("not angry")
    end

    it "supports mixed continuous and discrete attributes via braceless 4th positional Hash (README contract)" do
      labels = ["hunger", "color"]
      data = [
        [8, "red", "angry"],
        [6, "red", "angry"],
        [7, "red", "angry"],
        [7, "blue", "not angry"],
        [2, "red", "not angry"],
        [3, "blue", "not angry"],
        [2, "blue", "not angry"],
        [1, "red", "not angry"]
      ]
      tree = described_class.new(labels, data, "not angry", color: :discrete, hunger: :continuous)
      tree.train

      expect(tree.type(:color)).to eq(:discrete)
      expect(tree.type("hunger")).to eq(:continuous)
      expect(tree.type).to eq(color: :discrete, hunger: :continuous)
      expect(tree.predict([7, "red"])).to eq("angry")
      expect(tree.predict([2, "blue"])).to eq("not angry")
    end

    it "terminates deterministically and learns all 4 outcomes on discrete XOR with constant column" do
      labels = %i[a b c]
      data = [
        ["a1", "b0", "c0", "RED"],
        ["a1", "b1", "c1", "RED"],
        ["a1", "b1", "c0", "BLUE"],
        ["a1", "b0", "c1", "BLUE"]
      ]
      tree = described_class.new(labels, data, "RED", :discrete)
      tree.train

      expect(tree.predict(["a1", "b0", "c0"])).to eq("RED")
      expect(tree.predict(["a1", "b1", "c1"])).to eq("RED")
      expect(tree.predict(["a1", "b1", "c0"])).to eq("BLUE")
      expect(tree.predict(["a1", "b0", "c1"])).to eq("BLUE")
    end

    it "handles numerical attribute names and boolean labels on XOR without column-shift corruption (Issue #13)" do
      labels = [1, 2]
      data = [
        [1, 1, true],
        [1, 2, false],
        [2, 1, false],
        [2, 2, true]
      ]
      tree = described_class.new(labels, data, nil, :discrete)
      tree.train

      expect(tree.predict([1, 1])).to be(true)
      expect(tree.predict([1, 2])).to be(false)
      expect(tree.predict([2, 1])).to be(false)
      expect(tree.predict([2, 2])).to be(true)
    end
  end

  describe "API boundary, global hygiene, and legacy Marshal compatibility" do
    it "does not pollute Object or Array with global monkey-patches" do
      expect([1, 2].respond_to?(:entropy)).to be(false)
      expect([[1, 2]].respond_to?(:classification)).to be(false)
      expect(Object.new.respond_to?(:save_to_file)).to be(false)
      expect(Object.respond_to?(:load_from_file)).to be(false)
    end

    it "keeps DecisionTree::Node as exact 3-member Struct(:attribute, :threshold, :gain)" do
      expect(DecisionTree::Node.members).to eq(%i[attribute threshold gain])
      node = DecisionTree::Node.new("outlook", nil, 0.5)
      expect(node.attribute).to eq("outlook")
      expect(node.threshold).to be_nil
      expect(node.gain).to eq(0.5)
    end

    it "does not confuse attributes literally named after option keys in the 4th positional Hash" do
      labels = %i[max_depth criterion]
      data = [
        [10.0, "a", "high"],
        [1.0, "b", "low"]
      ]
      tree = described_class.new(labels, data, "low", max_depth: :continuous, criterion: :discrete)
      tree.train

      expect(tree.max_depth).to be_nil
      expect(tree.criterion).to eq(:entropy)
      expect(tree.predict([9.0, "a"])).to eq("high")
      expect(tree.predict([2.0, "b"])).to eq("low")
    end

    it "lazily imports legacy v0.5.0 Marshal-restored @tree instances where @root is absent" do
      legacy = described_class.allocate
      n_root = DecisionTree::Node.new("temp", 37.0, 0.9)
      n_sub = DecisionTree::Node.new("cough", nil, 0.5)
      legacy_hash = {
        n_root => {
          ">=" => { n_sub => { "yes" => "flu", "no" => "fever" } },
          "<"  => "healthy"
        }
      }
      legacy.instance_variable_set(:@attributes, ["temp", "cough"])
      legacy.instance_variable_set(:@data, [])
      legacy.instance_variable_set(:@default, "unknown")
      legacy.instance_variable_set(:@type, { temp: :continuous, cough: :discrete })
      legacy.instance_variable_set(:@tree, legacy_hash)

      dumped = Marshal.dump(legacy)
      restored = Marshal.load(dumped)

      expect(restored.predict([38.5, "yes"])).to eq("flu")
      expect(restored.predict([38.5, "no"])).to eq("fever")
      expect(restored.predict([36.5, "yes"])).to eq("healthy")
      expect(restored.predict([38.5, "unseen"])).to eq("unknown")

      # Retraining a Marshal-restored v0.5.0 instance works cleanly even without @raw_attributes
      restored.train([[35.0, "no", "healthy"], [39.5, "yes", "flu"]])
      expect(restored.predict([35.0, "no"])).to eq("healthy")
      expect(restored.predict([39.5, "yes"])).to eq("flu")
    end
  end

  describe "open issue regressions & edge cases" do
    it "handles pure single-class datasets without String#to_a NoMethodError (Issues #14 & #46)" do
      data = [
        ["myself", 0, "abc"],
        ["friend", 1, "abc"],
        ["family", 1, "abc"],
        ["other", 1, "abc"]
      ]
      tree = described_class.new(["relation", "flag"], data, "fallback", relation: :discrete, flag: :continuous)
      returned = tree.train

      expect(returned).to eq("abc")
      expect(tree.predict(["myself", 0])).to eq("abc")
      expect(tree.predict(["stranger", 99])).to eq("abc")
      expect(tree.predict_proba(["myself", 0])).to eq("abc" => 1.0)
      expect(tree.build_rules.size).to eq(1)
      expect(tree.ruleset.predict(["stranger", 99]).first).to eq("abc")
    end

    it "handles identical feature vectors with conflicting labels via majority vote (Issue #14)" do
      data = [
        [5, 1, "A"],
        [5, 1, "B"],
        [5, 1, "B"],
        [5, 1, "C"]
      ]
      tree = described_class.new(["x", "y"], data, "default", :continuous)
      tree.train

      expect(tree.predict([5, 1])).to eq("B")
      expect(tree.predict_proba([5, 1])).to eq("A" => 0.25, "B" => 0.5, "C" => 0.25)
    end

    it "handles empty training data gracefully" do
      tree = described_class.new(["x"], [], "fallback", :continuous)
      expect(tree.train).to eq("fallback")
      expect(tree.predict([42.0])).to eq("fallback")
      expect(tree.predict_proba([42.0])).to eq("fallback" => 1.0)
    end

    it "terminates cleanly on Issue #19 constant discrete + constant continuous + XOR dataset" do
      attributes = ["X0", "X1", "X2", "X3"]
      data = [
        ["a", 0, 1, 1, 1],
        ["a", 0, 1, 0, 0],
        ["a", 0, 0, 1, 0],
        ["a", 0, 0, 0, 1]
      ]
      data_type = { X0: :discrete, X1: :continuous, X2: :continuous, X3: :continuous }
      tree = described_class.new(attributes, data, 1, data_type)
      tree.train

      data.each do |row|
        expect(tree.predict(row[0..3])).to eq(row[4])
      end
    end

    it "preserves sample multiplicities instead of deduplicating rows before training" do
      # Feature `a` perfectly separates rare row [1, 0 -> :yes], while `b` separates
      # 100 copies of [0, 1 -> :yes] from 100 copies of [0, 0 -> :no].
      # Under v0.5.0's buggy pre-deduplication, all 4 distinct feature combinations
      # collapsed to weight 1, making `a` and `b` look very different from true frequencies.
      # At max_depth: 1, weighted entropy MUST split on `b` (200 rows separated vs 2 rows)!
      data = []
      100.times { data << [0, 1, :yes] }
      100.times { data << [0, 0, :no] }
      data << [1, 0, :yes]
      data << [1, 1, :no]

      tree = described_class.new(["a", "b"], data, :no, :discrete, max_depth: 1)
      tree.train

      expect(tree.predict([0, 1])).to eq(:yes)
      expect(tree.predict([0, 0])).to eq(:no)
    end

    it "returns @default on unseen discrete categories even when @default is nil or false" do
      data = [
        ["red", true],
        ["blue", true]
      ]

      tree_false = described_class.new(["color"], data + [["green", false]], false, :discrete)
      tree_false.train
      expect(tree_false.predict(["purple"])).to be(false)
      expect(tree_false.predict_proba(["purple"])).to eq(false => 1.0)

      tree_nil = described_class.new(["color"], data + [["green", false]], nil, :discrete)
      tree_nil.train
      expect(tree_nil.predict(["purple"])).to be_nil
      expect(tree_nil.predict_proba(["purple"])).to eq(nil => 1.0)
    end

    it " removes split discrete attributes using stable column indices even when values equal attribute names" do
      # Attribute "b" takes values "a" and "b", matching attribute names ["a", "b", "c"].
      # In v0.5.0, `attributes - [values[i]]` removed "a" and "b" from `attributes`,
      # shifting `attributes.index("c")` from 2 to 0 and reading the wrong column!
      attrs = ["a", "b", "c"]
      data = [
        ["x", "a", "target_1", :one],
        ["x", "a", "target_2", :two],
        ["x", "b", "target_1", :three],
        ["x", "b", "target_2", :four]
      ]
      tree = described_class.new(attrs, data, :none, :discrete)
      tree.train

      data.each do |row|
        expect(tree.predict(row[0..2])).to eq(row[3])
      end
    end

    it "handles heterogeneous discrete values (booleans, nil, symbols, 1 vs 1.0 vs '1') without sort crashes" do
      data = [
        [true, :t],
        [false, :f],
        [nil, :nil_cls],
        [1, :int_one],
        [1.0, :flt_one],
        ["1", :str_one],
        [:sym, :sym_cls]
      ]
      tree = described_class.new(["v"], data, :unknown, :discrete)
      tree.train

      data.each do |val, expected|
        expect(tree.predict([val])).to eq(expected)
      end
    end

    it "handles adjacent IEEE-754 floats, integers > 2^53, extreme floats, and Bignums without stack overflow" do
      adj_data = [[1.0, :low], [1.0.next_float, :high]]
      adj_tree = described_class.new(["x"], adj_data, :low, :continuous)
      adj_tree.train
      expect(adj_tree.predict([1.0])).to eq(:low)
      expect(adj_tree.predict([1.0.next_float])).to eq(:high)

      big_int_data = [[2**53, :low], [(2**53) + 1, :high]]
      big_int_tree = described_class.new(["x"], big_int_data, :low, :continuous)
      big_int_tree.train
      expect(big_int_tree.predict([2**53])).to eq(:low)
      expect(big_int_tree.predict([(2**53) + 1])).to eq(:high)

      huge_float_data = [[1.0e308, :low], [1.7e308, :high]]
      huge_float_tree = described_class.new(["x"], huge_float_data, :low, :continuous)
      huge_float_tree.train
      expect(huge_float_tree.predict([1.0e308])).to eq(:low)
      expect(huge_float_tree.predict([1.34e308])).to eq(:low)
      expect(huge_float_tree.predict([1.36e308])).to eq(:high)
      expect(huge_float_tree.predict([1.7e308])).to eq(:high)

      opp_sign_data = [[-1.0e308, :neg], [1.0e308, :pos]]
      opp_sign_tree = described_class.new(["x"], opp_sign_data, :neg, :continuous)
      opp_sign_tree.train
      # True midpoint is 0.0 (not 1.0e308 from difference overflow), so interior 1.0 routes to :pos
      expect(opp_sign_tree.predict([-1.0])).to eq(:neg)
      expect(opp_sign_tree.predict([1.0])).to eq(:pos)

      bignum_data = [[10**400, :low], [(10**400) + 1, :high]]
      bignum_tree = described_class.new(["x"], bignum_data, :low, :continuous)
      bignum_tree.train
      expect(bignum_tree.predict([10**400])).to eq(:low)
      expect(bignum_tree.predict([(10**400) + 1])).to eq(:high)
    end

    it "trains and predicts iteratively on deeply skewed trees (depth > 2,000) without SystemStackError" do
      # Alternating labels on strictly increasing 1D values forces depth = N - 1!
      n = 2_200
      data = Array.new(n) { |i| [i.to_f, i.even? ? :even : :odd] }
      tree = described_class.new(["x"], data, :even, :continuous)
      tree.train

      expect(tree.predict([0.0])).to eq(:even)
      expect(tree.predict([1.0])).to eq(:odd)
      expect(tree.predict([2_198.0])).to eq(:even)
      expect(tree.predict([2_199.0])).to eq(:odd)
      expect(tree.build_rules.length).to eq(n)
      expect(tree.to_dot).to start_with("digraph DecisionTree {")

      # Standard Ruby Marshal round-trips deep 2,200-level trees cleanly
      restored = Marshal.load(Marshal.dump(tree))
      expect(restored.predict([0.0])).to eq(:even)
      expect(restored.predict([2_199.0])).to eq(:odd)

      # #inspect stays compact and never dumps thousands of @data rows into irb
      expect(tree.inspect.length).to be < 120
      expect(tree.trained?).to be(true)
    end

    it "accepts wide rows (>= F + 1 with target at row.last) and extra keys in type Hash per v0.5.0" do
      tree = described_class.new(
        ["x"],
        [[1.0, :ignored_extra_col, :low], [10.0, :ignored_extra_col, :high]],
        :low,
        { x: :continuous, unused_extra_feature: :discrete }
      )
      tree.train
      expect(tree.predict([2.0, :extra_1, :extra_2])).to eq(:low)
      expect(tree.predict([9.0, :extra_1, :extra_2])).to eq(:high)
    end

    it "validates inputs strictly and keeps prior trained model intact when a re-fit fails" do
      tree = described_class.new(["x"], [[1.0, :a], [2.0, :b]], :a, :continuous)
      tree.train
      expect(tree.predict([1.0])).to eq(:a)

      expect { tree.train([[Float::NAN, :a]]) }.to raise_error(DecisionTree::InvalidDataError)
      expect { tree.train([[Float::INFINITY, :a]]) }.to raise_error(ArgumentError)
      expect { tree.train([[Complex(1, 2), :a]]) }.to raise_error(DecisionTree::InvalidDataError)
      expect { tree.train([[1.0]]) }.to raise_error(DecisionTree::InvalidDataError)

      # Original trained model remains untouched after failed re-fits.
      expect(tree.predict([1.0])).to eq(:a)
      expect(tree.predict([2.0])).to eq(:b)

      expect { tree.predict([Float::NAN]) }.to raise_error(DecisionTree::InvalidDataError)
      expect { tree.predict([]) }.to raise_error(DecisionTree::InvalidDataError)
      expect { described_class.new([:x, "x"], [], :a, :discrete) }.to raise_error(DecisionTree::InvalidDataError)
      expect { described_class.new(["x", "y"], [], :a, { x: :discrete }) }.to raise_error(DecisionTree::InvalidDataError)
      expect { described_class.new(["x"], [], :a, :discrete, bogus: 1) }.to raise_error(DecisionTree::InvalidDataError)
    end
  end
end
