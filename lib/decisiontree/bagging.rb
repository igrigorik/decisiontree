# frozen_string_literal: true

module DecisionTree
  # Bootstrap-Aggregated ("Bagging", Breiman 1996) ensemble of post-pruned `Ruleset`s.
  # Each estimator fits on an N-sample bootstrap draw with replacement and prunes
  # strictly on its disjoint out-of-bag (OOB) rows.
  class Bagging
    ALLOWED_OPTIONS = %i[n_estimators criterion max_depth min_samples_leaf random].freeze

    attr_accessor :classifiers
    attr_reader :attributes, :data, :default, :type, :n_estimators

    def initialize(attributes, data = [], default = nil, type = :discrete, options = {})
      tree_opts = Schema.parse_options!(options, allowed: ALLOWED_OPTIONS)
      Schema.check_rows!(data)
      schema = Schema.new(attributes, type, data: data.empty? ? nil : data)

      @raw_attributes = attributes.dup
      @attributes = schema.attributes
      @data = data
      @default = default
      @type = type
      @n_estimators = options.fetch(:n_estimators, 10)
      @random = options.fetch(:random, Random)
      @ruleset_options = tree_opts.merge(random: @random)
      @classifiers = []
    end

    def trained? = !@classifiers.empty?

    def train(data = @data, attributes = nil, default = @default)
      raw_attrs = attributes || @raw_attributes || @attributes
      Schema.check_rows!(data)
      schema = Schema.new(raw_attrs, @type, data: data)
      resolved_type = schema.effective_type_spec
      n = data.length

      trained = Array.new(@n_estimators) do
        rs = Ruleset.new(raw_attrs, [], default, resolved_type, @ruleset_options)
        if n == 0
          rs.train_on_split([], [], raw_attrs, default, resolved_type: resolved_type)
        else
          seen = Array.new(n, false)
          bootstrap = Array.new(n) do
            idx = @random.rand(n)
            seen[idx] = true
            data[idx]
          end
          oob = data.each_with_index.filter_map { |row, idx| row unless seen[idx] }
          rs.train_on_split(bootstrap, oob, raw_attrs, default, resolved_type: resolved_type)
        end
        rs
      end

      @raw_attributes = raw_attrs.dup
      @attributes = schema.attributes
      @data = data
      @default = default
      @classifiers = trained
    end

    def predict(test)
      Schema.check_test_row!(test, @attributes.length)
      return [@default, 0.0] if @classifiers.empty?

      weights = vote_weights(test)
      winner, best_weight = weights.max_by { |_, w| w }
      return [@default, 0.0] if best_weight.nil? || best_weight <= 0.0

      [winner, best_weight / @classifiers.length.to_f]
    end

    def predict_proba(test)
      Schema.check_test_row!(test, @attributes.length)
      return { @default => 1.0 } if @classifiers.empty?

      weights = vote_weights(test, positive_only: true)
      total = weights.values.sum(0.0)
      return { @default => 1.0 } if total <= 0.0

      weights.transform_values { |w| w / total }
    end

    def inspect
      "#<#{self.class} attributes=#{@attributes.inspect} estimators=#{@classifiers.length}/#{@n_estimators} default=#{@default.inspect} trained=#{trained?}>"
    end

    private

    def vote_weights(test, positive_only: false)
      @classifiers.each_with_object(Hash.new(0.0)) do |classifier, acc|
        pred, accuracy = classifier.predict(test)
        acc[pred] += accuracy if !positive_only || accuracy > 0.0
      end
    end
  end
end
