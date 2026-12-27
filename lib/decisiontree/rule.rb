# frozen_string_literal: true

module DecisionTree
  # Conjunctive `IF premise_1 AND ... AND premise_k THEN conclusion` rule
  # extracted from a root-to-leaf path of an `ID3Tree`.
  class Rule
    attr_accessor :premises, :conclusion
    attr_reader :attributes
    attr_writer :accuracy

    def initialize(attributes, premises = [], conclusion = nil)
      self.attributes = attributes
      @premises = premises
      @conclusion = conclusion
      @accuracy = nil
    end

    def attributes=(attrs)
      raise InvalidDataError, "Rule attributes must be an Array, got #{attrs.class}" unless attrs.is_a?(Array)

      @attributes = attrs.map(&:to_s)
    end

    # Evaluates premises dynamically against `@attributes` so in-place mutations
    # to `rule.attributes` or `rule.premises` never read stale column offsets.
    def matches?(test)
      Schema.check_test_row!(test, @attributes.length)

      @premises.all? do |node, branch|
        attr_name = node.attribute.to_s
        col_idx = @attributes.index { |a| a.to_s == attr_name }
        raise InvalidDataError, "Unknown rule premise attribute #{node.attribute.inspect}" unless col_idx

        val = test[col_idx]
        if node.threshold.nil?
          branch.eql?(val)
        else
          Schema.check_continuous!(val, node.attribute)
          (branch == ">=" && val >= node.threshold) || (branch == "<" && val < node.threshold)
        end
      end
    end

    def predict(test) = matches?(test) ? @conclusion : nil

    # Computes `[laplace_accuracy, matched_count]` in a single pass. Separating
    # `#matches?` from `#predict` ensures `nil` or `false` target labels never
    # corrupt coverage counts.
    def accuracy_and_coverage(data)
      Schema.check_rows!(data)
      min_width = @attributes.length + 1
      correct = 0
      total = 0

      data.each_with_index do |row, idx|
        unless row.is_a?(Array) && row.length >= min_width
          raise InvalidDataError,
                "Row #{idx} has width #{row.is_a?(Array) ? row.length : row.class}, expected >= #{min_width}"
        end
        next unless matches?(row)

        total += 1
        correct += 1 if row[-1].eql?(@conclusion)
      end

      [(correct + 1.0) / (total + 2.0), total]
    end

    def get_accuracy(data) = accuracy_and_coverage(data).first

    def accuracy(data = nil)
      data.nil? ? @accuracy : (@accuracy = get_accuracy(data))
    end

    def to_s
      lines = @premises.map do |node, branch|
        node.threshold.nil? ? "#{node.attribute} = #{branch}" : "#{node.attribute} #{branch} #{node.threshold}"
      end
      lines << "=> #{@conclusion} (#{accuracy})"
      lines.join("\n")
    end

    def inspect
      "#<#{self.class} premises=#{@premises.length} conclusion=#{@conclusion.inspect} accuracy=#{@accuracy.inspect}>"
    end
  end
end
