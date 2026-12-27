# frozen_string_literal: true

require "spec_helper"

RSpec.describe "Split criteria, regularization options, auto-typing, and differential oracle" do
  # Independent textbook impurity calculator for differential verification.
  def naive_entropy(labels)
    return 0.0 if labels.empty?

    n = labels.length.to_f
    labels.tally.values.sum do |c|
      p = c / n
      -p * Math.log2(p)
    end
  end

  def naive_gini(labels)
    return 0.0 if labels.empty?

    n = labels.length.to_f
    1.0 - labels.tally.values.sum { |c| (c / n)**2 }
  end

  describe "Impurity exactness against naive reference formulas" do
    it "matches naive Shannon entropy, Gain Ratio, and Gini decrease across multiclass splits" do
      col = [1.0, 2.0, 2.0, 4.0, 5.0, 8.0, 8.0, 10.0]
      raw_labels = %i[a a b a c b c c]
      label_ids = [0, 0, 1, 0, 2, 1, 2, 2]
      row_indices = (0...col.length).to_a
      parent_counts = [3, 2, 3]
      n_log2_n = DecisionTree::Impurity.build_n_log2_n(col.length)

      parent_h = DecisionTree::Impurity.entropy_from_counts(parent_counts, col.length, n_log2_n)
      parent_g = DecisionTree::Impurity.gini_from_counts(parent_counts, col.length)
      expect(parent_h).to be_within(1e-12).of(naive_entropy(raw_labels))
      expect(parent_g).to be_within(1e-12).of(naive_gini(raw_labels))

      # Brute-force all valid continuous cuts
      cuts = col.uniq.sort.each_cons(2).map { |a, b| (a + b) / 2.0 }
      expected_best_ig, expected_thresh = cuts.map do |t|
        gte = raw_labels.each_index.select { |i| col[i] >= t }.map { |i| raw_labels[i] }
        lt = raw_labels.each_index.select { |i| col[i] < t }.map { |i| raw_labels[i] }
        ig = naive_entropy(raw_labels) -
             ((gte.size.to_f / col.size) * naive_entropy(gte)) -
             ((lt.size.to_f / col.size) * naive_entropy(lt))
        [ig, t]
      end.max_by(&:first)

      schema_cls = DecisionTree.const_get(:Schema)
      splitter_cls = DecisionTree.const_get(:Splitter)
      schema = schema_cls.new(["x"], :continuous)

      splitter_ent = splitter_cls.new(
        columns: [col], labels: label_ids, num_classes: 3,
        schema: schema, criterion: :entropy, min_samples_leaf: 1
      )
      cand_ent = splitter_ent.best_split(row_indices, parent_counts, [false])
      expect(cand_ent.gain).to be_within(1e-12).of(expected_best_ig)
      expect(cand_ent.threshold).to be_within(1e-12).of(expected_thresh)

      expected_best_gini, expected_gini_thresh = cuts.map do |t|
        gte = raw_labels.each_index.select { |i| col[i] >= t }.map { |i| raw_labels[i] }
        lt = raw_labels.each_index.select { |i| col[i] < t }.map { |i| raw_labels[i] }
        dg = naive_gini(raw_labels) -
             ((gte.size.to_f / col.size) * naive_gini(gte)) -
             ((lt.size.to_f / col.size) * naive_gini(lt))
        [dg, t]
      end.max_by(&:first)

      splitter_gini = splitter_cls.new(
        columns: [col], labels: label_ids, num_classes: 3,
        schema: schema, criterion: :gini, min_samples_leaf: 1
      )
      cand_gini = splitter_gini.best_split(row_indices, parent_counts, [false])
      expect(cand_gini.gain).to be_within(1e-12).of(expected_best_gini)
      expect(cand_gini.threshold).to be_within(1e-12).of(expected_gini_thresh)
    end
  end

  describe "criterion: :gain_ratio (C4.5)" do
    it "resists high-cardinality ID attributes that trick raw :entropy into overfitting" do
      # `id` is unique per row (IG = 1.0, SI = log2(8) = 3.0 -> GR = 0.333),
      # whereas `signal` perfectly predicts the class in 2 buckets (IG = 1.0, SI = 1.0 -> GR = 1.0)!
      attrs = ["id", "signal"]
      data = Array.new(8) do |i|
        sig = i < 4 ? "good" : "bad"
        lbl = i < 4 ? :approve : :reject
        ["user_#{i}", sig, lbl]
      end

      id3 = DecisionTree::ID3Tree.new(attrs, data, :fallback, :discrete, criterion: :entropy)
      id3.train
      # ID3 picks `id` first because `id` ties at IG = 1.0 and comes earlier; unseen ID fails!
      expect(id3.tree.keys.first.attribute).to eq("id")
      expect(id3.predict(["user_999", "good"])).to eq(:fallback)

      c45 = DecisionTree::ID3Tree.new(attrs, data, :fallback, :discrete, criterion: :gain_ratio)
      c45.train
      # Gain Ratio penalizes 8-way `id` (GR = 1/3) and picks 2-way `signal` (GR = 1.0)!
      expect(c45.tree.keys.first.attribute).to eq("signal")
      expect(c45.predict(["user_999", "good"])).to eq(:approve)
      expect(c45.predict(["user_999", "bad"])).to eq(:reject)
    end

    it "applies Quinlan's above-average IG filter so 1-row outlier slivers do not beat real splits" do
      # 20 rows: 10 :pos, 10 :neg.
      # `sliver` isolates 1 pure :pos row vs 19 mixed rows (tiny IG ~ 0.053, tiny SI ~ 0.286 -> GR ~ 0.185).
      # `real_feature` separates 9 :pos + 1 :neg vs 1 :pos + 9 :neg (high IG ~ 0.531, SI = 1.0 -> GR ~ 0.531,
      # and even if `sliver` had higher raw ratio on larger N, its IG is well below mean IG).
      data = []
      data << ["outlier", "left", :pos]
      8.times { data << ["common", "left", :pos] }
      data << ["common", "left", :neg]
      data << ["common", "right", :pos]
      9.times { data << ["common", "right", :neg] }

      # On N = 100, sliver's raw IG/SI actually exceeds a noisy balanced feature unless filtered!
      big_data = []
      big_data << ["outlier", "left", :pos]
      34.times { big_data << ["common", "left", :pos] }
      15.times { big_data << ["common", "left", :neg] }
      15.times { big_data << ["common", "right", :pos] }
      35.times { big_data << ["common", "right", :neg] }

      tree = DecisionTree::ID3Tree.new(["sliver", "signal"], big_data, :neg, :discrete, criterion: :gain_ratio, max_depth: 1)
      tree.train

      expect(tree.tree.keys.first.attribute).to eq("signal")
    end
  end

  describe "criterion: :gini, type: :auto, max_depth, min_samples_leaf, and predict_proba" do
    it "auto-infers :continuous vs :discrete per column when type is :auto" do
      attrs = ["temp", "symptom"]
      data = [
        [36.5, "none", :healthy],
        [36.8, "cough", :healthy],
        [38.5, "cough", :flu],
        [39.2, "fever", :flu]
      ]
      tree = DecisionTree::ID3Tree.new(attrs, data, :healthy, :auto, criterion: :gini)
      tree.train

      expect(tree.type("temp")).to eq(:continuous)
      expect(tree.type("symptom")).to eq(:discrete)
      expect(tree.predict([39.0, "cough"])).to eq(:flu)
      expect(tree.predict([36.6, "none"])).to eq(:healthy)
    end

    it "resolves type: :auto across the full dataset before Ruleset holdout and Bagging bootstrap splits" do
      # 30 numeric rows + 1 sparse string row ('NA'): subsamples that miss 'NA' must NOT
      # infer :continuous and then crash when scoring the holdout / OOB rows containing 'NA'!
      sparse_mixed = Array.new(15) { |i| [i % 2, 10.0, :low] } +
                     Array.new(15) { |i| [i % 2, 90.0, :high] } +
                     [["NA", 95.0, :high]]

      rs = DecisionTree::Ruleset.new(["maybe_str", "score"], sparse_mixed, :low, :auto, random: Random.new(3))
      rs.train
      expect(rs.predict(["NA", 95.0]).first).to eq(:high)

      bag = DecisionTree::Bagging.new(["maybe_str", "score"], sparse_mixed, :low, :auto, n_estimators: 12, random: Random.new(4))
      bag.train
      expect(bag.predict(["NA", 95.0]).first).to eq(:high)
      expect(bag.predict([5, 10.0]).first).to eq(:low)
    end

    it "enforces max_depth and min_samples_leaf regularization and returns calibrated leaf probabilities" do
      data = [
        [1.0, :a],
        [2.0, :a],
        [3.0, :a],
        [4.0, :b],
        [10.0, :b],
        [11.0, :b],
        [12.0, :b],
        [13.0, :a]
      ]
      tree = DecisionTree::ID3Tree.new(["x"], data, :a, :continuous, max_depth: 1, min_samples_leaf: 4)
      tree.train

      # Only cut with >= 4 rows per leaf is between 4.0 and 10.0 (4 rows `< 7.0`: 3 :a, 1 :b; 4 rows `>= 7.0`: 3 :b, 1 :a).
      expect(tree.predict([2.5])).to eq(:a)
      expect(tree.predict_proba([2.5])).to eq(a: 0.75, b: 0.25)
      expect(tree.predict([10.5])).to eq(:b)
      expect(tree.predict_proba([10.5])).to eq(a: 0.25, b: 0.75)
      expect(tree.predict_proba([10.5]).values.sum).to be_within(1e-12).of(1.0)
    end
  end

  describe "differential consistency on random consistent mixed datasets" do
    it "memorizes 100% of consistent training feature vectors across all 3 criteria" do
      rng = Random.new(2026)
      attrs = ["num1", "cat1", "num2", "cat2"]
      type_map = { num1: :continuous, cat1: :discrete, num2: :continuous, cat2: :discrete }
      cats = %w[alpha beta gamma]

      # Generate distinct feature vectors with deterministic ground-truth rule
      seen_features = {}
      data = []
      while data.length < 80
        n1 = rng.rand(0..20) * 1.5
        c1 = cats[rng.rand(cats.length)]
        n2 = rng.rand(-10..10).to_f
        c2 = cats[rng.rand(cats.length)]
        feats = [n1, c1, n2, c2]
        next if seen_features.key?(feats)

        label = if (n1 > 12.0 && c1 != "gamma") || (c2 == "alpha" && n2 < 0.0)
          "positive"
        else
          "negative"
        end
        seen_features[feats] = label
        data << (feats + [label])
      end

      %i[entropy gain_ratio gini].each do |crit|
        tree = DecisionTree::ID3Tree.new(attrs, data, "negative", type_map, criterion: crit)
        tree.train
        data.each do |row|
          expect(tree.predict(row[0..3])).to eq(row[4]), "Mismatch under criterion=#{crit} for row=#{row.inspect}"
        end
      end
    end
  end
end
