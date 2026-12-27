# frozen_string_literal: true

require_relative "version"
require_relative "errors"
require_relative "node"
require_relative "impurity"
require_relative "schema"
require_relative "dot_printer"
require_relative "rule"
require_relative "ruleset"
require_relative "bagging"

module DecisionTree
  private_constant :Internal, :Schema, :Splitter, :DotPrinter
  # Iterative decision tree classifier supporting discrete, continuous, and mixed
  # feature schemas with Information Gain (`:entropy`, ID3 default), Gain Ratio
  # (`:gain_ratio`, C4.5), and Gini impurity (`:gini`, CART).
  #
  # Key design invariants:
  # - `options = {}` is a 5th positional Hash (never Ruby kwargs) so the v0.5.0
  #   braceless 4th-arg Hash `ID3Tree.new(labels, data, default, a: :discrete, b: :continuous)`
  #   binds cleanly on Ruby 3+.
  # - Every training row preserves unit sample weight (fixing v0.5.0's pre-deduplication
  #   bias); termination is guaranteed by admitting only splits with `>= 2` children
  #   satisfying `min_samples_leaf`.
  # - Fitting, prediction, rule extraction, and DOT export are fully iterative
  #   (`depth = O(N)` never overflows the call stack).
  class ID3Tree
    UNSET = Object.new.freeze
    private_constant :UNSET

    BuildTask = Struct.new(:rows, :discrete_mask, :depth, :target, :slot)
    private_constant :BuildTask

    attr_reader :attributes, :data, :default, :tree, :criterion, :max_depth, :min_samples_leaf

    def initialize(attributes, data = [], default = nil, type = :discrete, options = {})
      parsed = Schema.parse_options!(options)
      Schema.check_rows!(data)

      @schema = Schema.new(attributes, type)
      @attributes = @schema.attributes
      @num_attrs = @attributes.length
      @data = data
      @default = default
      @type = type
      @criterion = parsed[:criterion]
      @max_depth = parsed[:max_depth]
      @min_samples_leaf = parsed[:min_samples_leaf]
      @imported_from_legacy = false
      @root = nil
      @tree = {}
    end

    def trained?
      !@root.nil? || (defined?(@tree) && !@tree.nil? && @tree != {})
    end

    # Fits atomically and exports a v0.5.0 `{ DecisionTree::Node => { branch => ... } }`
    # snapshot Hash (or scalar leaf prediction for single-node trees).
    def train(data = @data, attributes = nil, default = @default)
      raw_attrs = attributes || @schema&.raw_attributes || @attributes
      Schema.check_rows!(data)

      new_schema = Schema.new(raw_attrs, @type, data: data)
      new_root = if data.empty?
        Internal::Leaf.new(default, {}, 0)
      else
        columns, encoded_labels, label_table = new_schema.compile(data)
        build_internal_tree(columns, encoded_labels, label_table, new_schema)
      end
      new_tree = export_legacy_tree(new_root)

      @schema = new_schema
      @attributes = new_schema.attributes
      @num_attrs = @attributes.length
      @data = data
      @default = default
      @imported_from_legacy = false
      @root = new_root
      @tree = new_tree
    end

    def type(attribute = nil)
      attribute.nil? ? @type : current_schema.type_for(attribute)
    end

    def predict(test)
      leaf = descend_to_leaf(test)
      leaf ? leaf.prediction : @default
    end

    def predict_proba(test)
      leaf = descend_to_leaf(test)
      leaf ? leaf.probabilities : { @default => 1.0 }
    end

    def to_dot
      ensure_root! if @root.nil?
      DotPrinter.to_dot(@root, @default)
    end

    def graph(filename, file_type = "png", dot_cmd: "dot")
      ensure_root! if @root.nil?
      DotPrinter.graph(@root, @default, filename, file_type, dot_cmd: dot_cmd)
    end

    def build_rules(custom_tree = UNSET)
      if custom_tree.equal?(UNSET)
        ensure_root! if @root.nil?
        return [] if @root.nil?

        rules = extract_rules(@root)
        if @imported_from_legacy && defined?(@data) && @data.is_a?(Array) && !@data.empty?
          rules.each { |r| r.accuracy(@data) }
        end
        return rules
      end

      return [] if custom_tree == {}

      extract_rules(import_legacy_tree(custom_tree))
    end

    def ruleset
      ensure_root! if @root.nil?
      backing_data = defined?(@data) && @data.is_a?(Array) ? @data : []
      rs = Ruleset.new(
        @attributes,
        backing_data,
        @default,
        current_schema.effective_type_spec,
        criterion: @criterion,
        max_depth: @max_depth,
        min_samples_leaf: @min_samples_leaf
      )
      rules = @root.nil? || (@root.leaf? && @root.total_count == 0) ? [] : build_rules
      rs.rules = rules.sort_by.with_index { |r, idx| [-(r.accuracy || 0.5), idx] }
      rs
    end
    alias rule_set ruleset

    def inspect
      "#<#{self.class} attributes=#{@attributes.inspect} criterion=#{@criterion.inspect} trained=#{trained?}>"
    end

    private

    def current_schema
      @schema ||= begin
        @attributes = @attributes.map(&:to_s) if @attributes && !@attributes.all?(String)
        @num_attrs = @attributes&.length || 0
        @criterion ||= :entropy
        @min_samples_leaf ||= 1
        Schema.new(@attributes, @type, data: defined?(@data) ? @data : nil)
      end
    end

    def build_internal_tree(columns, encoded_labels, label_table, schema)
      num_classes = label_table.length
      splitter = Splitter.new(
        columns: columns,
        labels: encoded_labels,
        num_classes: num_classes,
        schema: schema,
        criterion: @criterion,
        min_samples_leaf: @min_samples_leaf
      )

      holder = {}
      stack = [BuildTask.new((0...encoded_labels.length).to_a, schema.discrete_mask, 0, holder, :root)]

      until stack.empty?
        task = stack.pop
        rows = task.rows
        total = rows.length

        counts = Array.new(num_classes, 0)
        rows.each { |rid| counts[encoded_labels[rid]] += 1 }

        present_classes = counts.count(&:positive?)
        majority = label_table[counts.index(counts.max)]

        if present_classes <= 1 || (@max_depth && task.depth >= @max_depth) || total < 2 * @min_samples_leaf
          task.target[task.slot] = make_leaf(majority, counts, label_table, total)
          next
        end

        best = splitter.best_split(rows, counts, task.discrete_mask)
        unless best
          task.target[task.slot] = make_leaf(majority, counts, label_table, total)
          next
        end

        col = best.col_index
        col_data = columns[col]
        attr_name = schema.attributes[col]

        if best.continuous
          gte_rows, lt_rows = rows.partition { |rid| col_data[rid] >= best.threshold }
          split = Internal::ContinuousSplit.new(col, attr_name, best.threshold, best.gain)
          task.target[task.slot] = split
          stack << BuildTask.new(lt_rows, task.discrete_mask, task.depth + 1, split, "<")
          stack << BuildTask.new(gte_rows, task.discrete_mask, task.depth + 1, split, ">=")
        else
          buckets = rows.group_by { |rid| col_data[rid] }
          child_mask = task.discrete_mask.dup.tap { |m| m[col] = false }
          split = Internal::DiscreteSplit.new(col, attr_name, best.gain, buckets.transform_values { nil })
          task.target[task.slot] = split
          buckets.reverse_each do |branch_val, child_rows|
            stack << BuildTask.new(child_rows, child_mask, task.depth + 1, split, branch_val)
          end
        end
      end

      holder[:root]
    end

    def make_leaf(majority, counts, label_table, total)
      class_counts = counts.each_with_index.each_with_object({}) do |(c, k), acc|
        acc[label_table[k]] = c if c > 0
      end
      Internal::Leaf.new(majority, class_counts, total)
    end

    def export_legacy_tree(root)
      return {} unless root
      return root.prediction if root.leaf?

      holder = {}
      stack = [[root, holder, :root]]

      until stack.empty?
        node, target, key = stack.pop
        if node.leaf?
          target[key] = node.prediction
        else
          branches = {}
          target[key] = { node.to_public_node => branches }
          node.each_branch_reverse { |label, child| stack << [child, branches, label] }
        end
      end

      holder[:root]
    end

    def ensure_root!
      current_schema
      return if @root || !defined?(@tree) || @tree.nil? || @tree == {}

      @imported_from_legacy = true
      @root = import_legacy_tree(@tree)
    end

    def import_legacy_tree(legacy_tree)
      schema = current_schema
      return nil if legacy_tree == {}
      unless legacy_tree.is_a?(Hash) && legacy_tree.size == 1 && legacy_tree.keys.first.is_a?(Node)
        return Internal::Leaf.new(legacy_tree, { legacy_tree => 1 }, 1)
      end

      holder = {}
      stack = [[legacy_tree, holder, :root]]

      until stack.empty?
        sub, target, slot = stack.pop
        unless sub.is_a?(Hash) && sub.size == 1 && sub.keys.first.is_a?(Node)
          target[slot] = Internal::Leaf.new(sub, { sub => 1 }, 1)
          next
        end

        pub_node, branches = sub.first
        raise InvalidDataError, "Malformed branches for legacy Node #{pub_node.inspect}" unless branches.is_a?(Hash)

        attr_str = pub_node.attribute.to_s
        col_idx = schema.index_of(attr_str)
        raise InvalidDataError, "Unknown attribute #{attr_str.inspect} in legacy tree" unless col_idx

        if schema.continuous?(col_idx)
          Schema.check_continuous!(pub_node.threshold, attr_str)
          unless branches.key?(">=") && branches.key?("<")
            raise InvalidDataError, "Legacy continuous node '#{attr_str}' missing '>=' or '<' branch"
          end
          split = Internal::ContinuousSplit.new(col_idx, attr_str, pub_node.threshold, pub_node.gain)
          target[slot] = split
          stack << [branches["<"], split, "<"]
          stack << [branches[">="], split, ">="]
        else
          split = Internal::DiscreteSplit.new(col_idx, attr_str, pub_node.gain, branches.transform_values { nil })
          target[slot] = split
          branches.reverse_each { |b_val, b_child| stack << [b_child, split, b_val] }
        end
      end

      holder[:root]
    end

    # YJIT-optimized descent:
    # - `is_a?` on leaf classes compiles to YJIT's inline `gen_is_a` pointer check
    #   (whereas `case when Class` emits `Module#===` sends + constant lookups).
    # - Inline fast-path type checks keep `Schema` validation calls strictly on
    #   cold error/Rational paths, avoiding per-hop ISEQ frames and `curr.attribute` loads.
    def descend_to_leaf(test)
      ensure_root! if @root.nil?
      Schema.check_test_row!(test, @num_attrs) unless test.is_a?(Array) && test.length >= @num_attrs
      curr = @root

      while curr
        if curr.is_a?(Internal::ContinuousSplit)
          val = test[curr.col_index]
          unless (val.is_a?(Float) && val.finite?) || val.is_a?(Integer)
            Schema.check_continuous!(val, curr.attribute)
          end
          curr = val >= curr.threshold ? curr.gte_child : curr.lt_child
        elsif curr.is_a?(Internal::Leaf)
          return curr
        else
          curr = curr.children[test[curr.col_index]]
        end
      end
    end

    def extract_rules(root)
      return [] unless root

      rules = []
      stack = [[root, []]]

      until stack.empty?
        node, path = stack.pop
        if node.leaf?
          rule = Rule.new(@attributes, path, node.prediction)
          rule.accuracy = node.laplace_accuracy if node.total_count > 0
          rules << rule
        else
          pub = node.to_public_node
          node.each_branch_reverse { |branch, child| stack << [child, [*path, [pub, branch]]] }
        end
      end

      rules
    end
  end
end
