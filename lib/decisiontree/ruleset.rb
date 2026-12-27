# frozen_string_literal: true

module DecisionTree
  # C4.5-style post-pruned decision list: fits an `ID3Tree` on ~2/3 of the data,
  # converts root-to-leaf paths into `Rule`s, greedily prunes trailing premises
  # on the disjoint ~1/3 holdout set, and ranks rules by Laplace accuracy.
  class Ruleset
    ALLOWED_OPTIONS = %i[criterion max_depth min_samples_leaf random].freeze

    attr_accessor :rules
    attr_reader :attributes, :default, :type, :train_data, :prune_data

    def initialize(attributes, data = [], default = nil, type = :discrete, options = {})
      @tree_options = Schema.parse_options!(options, allowed: ALLOWED_OPTIONS)
      Schema.check_rows!(data)
      schema = Schema.new(attributes, type, data: data.empty? ? nil : data)

      @raw_attributes = attributes.dup
      @attributes = schema.attributes
      @default = default
      @type = type
      @random = options.fetch(:random, Random)
      @rules = []
      @trained = false
      @source_data = data
      @train_data, @prune_data = split_holdout(data)
    end

    def trained? = @trained || !@rules.empty?

    # Resolves `:auto` column types across the full dataset prior to holdout
    # splitting so sparse string categories never diverge between fit and prune.
    def train(train_data = nil, attributes = nil, default = @default)
      raw_attrs = attributes || @raw_attributes || @attributes
      if train_data.nil? || train_data.equal?(@train_data)
        full_rows = @source_data || (@train_data + @prune_data)
        fit_rows, holdout_rows = @train_data, @prune_data
      else
        Schema.check_rows!(train_data)
        full_rows = train_data
        fit_rows, holdout_rows = split_holdout(train_data)
      end

      resolved_type = Schema.new(raw_attrs, @type, data: full_rows).effective_type_spec
      result = train_on_split(fit_rows, holdout_rows, raw_attrs, default, resolved_type: resolved_type)
      @source_data = full_rows
      result
    end

    def train_on_split(fit_rows, holdout_rows, attributes = @attributes, default = @default, resolved_type: nil)
      effective_type = resolved_type || Schema.new(attributes, @type, data: fit_rows + holdout_rows).effective_type_spec
      norm_attrs = Schema.normalize_attributes!(attributes)

      pruned_rules = if fit_rows.empty?
        []
      else
        dec_tree = ID3Tree.new(attributes, fit_rows, default, effective_type, @tree_options)
        dec_tree.train
        prune_rules(dec_tree.build_rules, holdout_rows)
      end

      @raw_attributes = attributes.dup
      @attributes = norm_attrs
      @default = default
      @train_data = fit_rows
      @prune_data = holdout_rows
      @trained = true
      @rules = pruned_rules
    end

    def prune(data = @prune_data)
      @rules = prune_rules(@rules, data)
    end

    def predict(test)
      Schema.check_test_row!(test, @attributes.length)
      matched = @rules.find { |r| r.matches?(test) }
      matched ? [matched.conclusion, matched.accuracy || 0.0] : [@default, 0.0]
    end

    def to_s
      @rules.map { |rule| "#{rule}\n\n" }.join
    end

    def inspect
      "#<#{self.class} attributes=#{@attributes.inspect} rules=#{@rules.length} default=#{@default.inspect} trained=#{trained?}>"
    end

    private

    # Never collapses non-trivial rules down to `premises = []` (which would shadow
    # subsequent rules and `@default`), and requires holdout coverage `> 0` to drop premises.
    def prune_rules(rules_list, data)
      if data && !data.empty?
        rules_list.each do |rule|
          while rule.premises.length > 1
            acc_before, _ = rule.accuracy_and_coverage(data)
            popped = rule.premises.pop
            acc_after, cov_after = rule.accuracy_and_coverage(data)

            if cov_after > 0 && acc_after >= acc_before
              rule.accuracy = acc_after
            else
              rule.premises.push(popped)
              break
            end
          end
          rule.accuracy(data)
        end
      end

      rules_list.sort_by.with_index { |r, idx| [-(r.accuracy || 0.5), idx] }
    end

    def split_holdout(rows)
      return [[], []] if rows.empty?

      mixed = rows.shuffle(random: @random)
      return [mixed, []] if mixed.length < 3

      cut = (mixed.length * 0.67).to_i.clamp(1, mixed.length - 1)
      [mixed[0, cut], mixed[cut..]]
    end
  end

  RuleSet = Ruleset
end
