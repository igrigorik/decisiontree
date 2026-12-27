# frozen_string_literal: true

require "spec_helper"

RSpec.describe "Rule, Ruleset, and Bagging" do
  let(:mixed_attrs) { ["hunger", "color"] }
  let(:mixed_types) { { color: :discrete, hunger: :continuous } }
  let(:mixed_data) do
    [
      [8, "red", "angry"],
      [6, "red", "angry"],
      [7, "red", "angry"],
      [7, "blue", "not angry"],
      [2, "red", "not angry"],
      [3, "blue", "not angry"],
      [2, "blue", "not angry"],
      [1, "red", "not angry"]
    ]
  end

  describe DecisionTree::Rule do
    it "agrees 100% with ID3Tree#predict across unpruned mixed discrete+continuous trees (fixes A7)" do
      tree = DecisionTree::ID3Tree.new(mixed_attrs, mixed_data, "not angry", mixed_types)
      tree.train

      rules = tree.build_rules
      expect(rules).not_to be_empty

      # Also supports passing a mutated legacy @tree Hash explicitly to build_rules(custom_tree)
      mutated_hash = {
        DecisionTree::Node.new("color", nil, 0.5) => {
          "red"  => "custom_red",
          "blue" => "custom_blue"
        }
      }
      custom_rules = tree.build_rules(mutated_hash)
      expect(custom_rules.map(&:conclusion)).to contain_exactly("custom_red", "custom_blue")

      # In-place mutation of rule.attributes updates column lookup dynamically
      manual_rule = DecisionTree::Rule.new(["a", "b"], [[DecisionTree::Node.new("b", nil, 0.1), "yes"]], :ok)
      expect(manual_rule.predict(["no", "yes"])).to eq(:ok)
      manual_rule.attributes.reverse!
      expect(manual_rule.predict(["yes", "no"])).to eq(:ok)

      mixed_data.each do |row|
        matched = rules.select { |r| r.matches?(row[0..1]) }
        expect(matched.length).to eq(1)
        expect(matched.first.predict(row[0..1])).to eq(tree.predict(row[0..1]))
      end

      # Discrete premises in mixed trees format as `color = red`, never `color red 1`
      rendered = rules.map(&:to_s).join("\n")
      expect(rendered).to include("color = red")
      expect(rendered).to include("hunger >=")
    end

    it "computes exact Laplace accuracy in O(leaves) via ID3Tree#ruleset matching Rule#get_accuracy" do
      tree = DecisionTree::ID3Tree.new(mixed_attrs, mixed_data, "not angry", mixed_types)
      tree.train

      rs = tree.ruleset
      expect(tree.rule_set.rules.map(&:to_s)).to eq(rs.rules.map(&:to_s))

      rs.rules.each do |rule|
        expect(rule.accuracy).not_to be_nil
        expect(rule.accuracy).to be_within(1e-15).of(rule.get_accuracy(mixed_data))
      end

      expect(rs.predict([7, "red"]).first).to eq("angry")
      expect(rs.predict([2, "blue"]).first).to eq("not angry")

      # Calling #train on a tree-derived ruleset retains @data rather than collapsing to empty
      rs.train
      expect(rs.rules).not_to be_empty
      expect(rs.predict([2, "blue"]).first).to eq("not angry")
    end

    it "handles nil and false target labels without inflating Rule#get_accuracy > 1.0 or dropping predictions" do
      data = [
        ["a", nil],
        ["a", nil],
        ["b", false],
        ["b", false]
      ]
      tree = DecisionTree::ID3Tree.new(["k"], data, :fallback, :discrete)
      tree.train

      rs = tree.ruleset
      rs.rules.each do |r|
        expect(r.get_accuracy(data)).to be <= 1.0
        expect(r.get_accuracy(data)).to be > 0.0
      end

      pred_a, acc_a = rs.predict(["a"])
      expect(pred_a).to be_nil
      expect(acc_a).to be_within(1e-12).of(3.0 / 4.0)

      pred_b, acc_b = rs.predict(["b"])
      expect(pred_b).to be(false)
      expect(acc_b).to be_within(1e-12).of(3.0 / 4.0)

      expect(rs.predict(["unseen"])).to eq([:fallback, 0.0])
    end
  end

  describe DecisionTree::Ruleset do
    it "aliases DecisionTree::RuleSet to DecisionTree::Ruleset" do
      expect(DecisionTree::RuleSet).to eq(DecisionTree::Ruleset)
    end

    it "handles tiny 0, 1, and 2 row datasets without duplicating rows via 0..-1 slice bug" do
      rs_empty = described_class.new(["x"], [], "def", :discrete, random: Random.new(1))
      rs_empty.train
      expect(rs_empty.train_data).to eq([])
      expect(rs_empty.prune_data).to eq([])
      expect(rs_empty.predict(["any"])).to eq(["def", 0.0])

      bag_empty = DecisionTree::Bagging.new(["x"], [], "def", :discrete, n_estimators: 3, random: Random.new(1))
      bag_empty.train
      expect(bag_empty.predict(["any"])).to eq(["def", 0.0])

      one_row = [["a", "only"]]
      rs_one = described_class.new(["x"], one_row, "def", :discrete, random: Random.new(1))
      expect(rs_one.train_data.length + rs_one.prune_data.length).to eq(1)
      rs_one.train
      expect(rs_one.predict(["a"]).first).to eq("only")
    end

    it "prunes noisy rules on disjoint holdout data and never collapses multi-branch rules to empty premises" do
      rng = Random.new(7)
      # True rule depends ONLY on `signal`; `noise1` and `noise2` are irrelevant distractions.
      data = Array.new(60) do |i|
        sig = i < 30 ? "yes" : "no"
        n1 = %w[x y z][rng.rand(3)]
        n2 = rng.rand(0..10).to_f
        lbl = sig == "yes" ? 1 : 0
        [sig, n1, n2, lbl]
      end

      rs = described_class.new(
        ["signal", "noise1", "noise2"],
        data,
        0,
        { signal: :discrete, noise1: :discrete, noise2: :continuous },
        random: Random.new(42)
      )
      expect(rs.train_data.length + rs.prune_data.length).to eq(data.length)
      rs.train

      rs.rules.each do |r|
        expect(r.premises).not_to be_empty
      end

      expect(rs.predict(["yes", "z", 9.0]).first).to eq(1)
      expect(rs.predict(["no", "x", 1.0]).first).to eq(0)
    end
  end

  describe DecisionTree::Bagging do
    it "bootstraps with replacement, prunes strictly on out-of-bag rows, and never writes to stdout" do
      rng_data = Random.new(99)
      # Construct unique row objects so object identity proves exact OOB disjointness!
      data = Array.new(40) do |i|
        x = i < 20 ? rng_data.rand(0.0..4.5) : rng_data.rand(5.5..10.0)
        y = rng_data.rand(0.0..10.0)
        [x, y, i < 20 ? "low" : "high"]
      end

      bag = described_class.new(["x", "y"], data, "low", :continuous, n_estimators: 8, random: Random.new(1234))

      expect { bag.train }.not_to output.to_stdout
      expect(bag.classifiers.length).to eq(8)

      # Verify each learner trained on N=40 bootstrap samples (with duplicates) and
      # pruned strictly on out-of-bag rows that never appeared in its training set!
      saw_duplicates = false
      bag.classifiers.each do |rs|
        expect(rs.train_data.length).to eq(data.length)
        train_ids = rs.train_data.map(&:__id__).to_h { |id| [id, true] }
        saw_duplicates ||= (train_ids.size < data.length)
        rs.prune_data.each do |oob_row|
          expect(train_ids).not_to have_key(oob_row.__id__)
        end
      end
      expect(saw_duplicates).to be(true)

      pred_low, conf_low = bag.predict([2.0, 5.0])
      expect(pred_low).to eq("low")
      expect(conf_low).to be > 0.5

      pred_high, conf_high = bag.predict([8.0, 5.0])
      expect(pred_high).to eq("high")
      expect(conf_high).to be > 0.5

      proba = bag.predict_proba([8.0, 5.0])
      expect(proba.values.sum).to be_within(1e-12).of(1.0)
      expect(proba["high"]).to be > 0.5
    end

    it "is 100% deterministic when seeded with random: Random.new(seed)" do
      bag1 = described_class.new(mixed_attrs, mixed_data, "not angry", mixed_types, random: Random.new(777))
      bag2 = described_class.new(mixed_attrs, mixed_data, "not angry", mixed_types, random: Random.new(777))
      bag1.train
      bag2.train

      expect(bag1.classifiers.map(&:to_s)).to eq(bag2.classifiers.map(&:to_s))
      expect(bag1.predict([7, "red"])).to eq(bag2.predict([7, "red"]))
    end
  end
end
