# frozen_string_literal: true

module DecisionTree
  # Public 3-field Struct preserved verbatim from v0.5.0 (`ID3Tree#train` Hash keys
  # and `Rule#premises` `[Node, branch]` pairs).
  Node = Struct.new(:attribute, :threshold, :gain)

  # Polymorphic internal AST classes. Plain Ruby classes with fixed `#initialize`
  # ivar order give CRuby 3.2+ stable Object Shapes, inline `T_OBJECT` embedded
  # slots, and single-instruction YJIT `attr_reader` loads (`LDR`) + `gen_is_a`
  # class-pointer checks in `#predict`.
  module Internal
    class Leaf
      attr_reader :prediction, :class_counts, :total_count

      def initialize(prediction, class_counts, total_count)
        @prediction = prediction
        @class_counts = class_counts
        @total_count = total_count
      end

      def leaf? = true

      def probabilities
        return { @prediction => 1.0 } if @total_count <= 0 || @class_counts.empty?

        inv = 1.0 / @total_count
        @class_counts.transform_values { |c| c * inv }
      end

      def laplace_accuracy
        (@class_counts.fetch(@prediction, 0) + 1.0) / (@total_count + 2.0)
      end
    end

    class DiscreteSplit
      attr_reader :col_index, :attribute, :gain, :children

      def initialize(col_index, attribute, gain, children)
        @col_index = col_index
        @attribute = attribute
        @gain = gain
        @children = children
      end

      def leaf? = false
      def to_public_node = Node.new(@attribute, nil, @gain)
      def dot_edge_label(branch) = branch.nil? ? "nil" : branch.to_s

      def []=(branch, child)
        @children[branch] = child
      end

      def each_branch_reverse(&block)
        @children.reverse_each(&block)
      end
    end

    class ContinuousSplit
      attr_reader :col_index, :attribute, :threshold, :gain
      attr_accessor :gte_child, :lt_child

      def initialize(col_index, attribute, threshold, gain, gte_child = nil, lt_child = nil)
        @col_index = col_index
        @attribute = attribute
        @threshold = threshold
        @gain = gain
        @gte_child = gte_child
        @lt_child = lt_child
      end

      def leaf? = false
      def to_public_node = Node.new(@attribute, @threshold, @gain)
      def dot_edge_label(branch) = "#{branch} #{@threshold}"

      def []=(branch, child)
        branch == "<" ? (@lt_child = child) : (@gte_child = child)
      end

      # Yields `<` first, then `>=`, so LIFO stack pop visits `>=` before `<` (v0.5.0 order).
      def each_branch_reverse
        yield "<", @lt_child
        yield ">=", @gte_child
      end
    end
  end
end
