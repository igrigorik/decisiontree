# frozen_string_literal: true

module DecisionTree
  # Pure impurity math functions (`:entropy`, `:gain_ratio`, `:gini`).
  module Impurity
    VALID_CRITERIA = %i[entropy gain_ratio gini].freeze
    ZERO_TOLERANCE = 1e-12

    Candidate = Struct.new(:col_index, :continuous, :threshold, :gain, :info_gain, :split_info)

    module_function

    def build_n_log2_n(max_n)
      table = Array.new(max_n + 1, 0.0)
      (2..max_n).each { |x| table[x] = x * Math.log2(x) }
      table
    end

    def entropy_from_counts(counts, total, n_log2_n)
      return 0.0 if total <= 1 || counts.include?(total)

      sum_c_log_c = counts.sum(0.0) { |c| c > 1 ? n_log2_n[c] : 0.0 }
      clamp_zero((n_log2_n[total] - sum_c_log_c) / total)
    end

    def gini_from_counts(counts, total)
      return 0.0 if total <= 1 || counts.include?(total)

      sum_sq = counts.sum(0) { |c| c * c }
      clamp_zero(1.0 - (sum_sq.to_f / (total * total)))
    end

    # Guarantees `a < midpoint <= b` across ordinary floats (bit-identical to v0.5.0),
    # extreme floats near `±Float::MAX`, adjacent IEEE-754 floats, and Bignums.
    def safe_midpoint(a, b)
      if (a.is_a?(Integer) && a.bit_length > 1023) || (b.is_a?(Integer) && b.bit_length > 1023)
        if a.is_a?(Integer) && b.is_a?(Integer)
          int_mid = a + ((b - a) / 2)
          return int_mid if a < int_mid && int_mid <= b
        end
        return b
      end

      af = a.to_f
      bf = b.to_f
      mid = (af + bf) / 2.0
      return mid if mid.finite? && a < mid && mid <= b

      half_sum = (af / 2.0) + (bf / 2.0)
      return half_sum if half_sum.finite? && a < half_sum && half_sum <= b

      b
    end

    def clamp_zero(val)
      val.abs < ZERO_TOLERANCE ? 0.0 : val
    end
  end

  # Holds the fit-time columnar dataset and precomputed `n * log2(n)` table so
  # evaluating a tree node is a clean `splitter.best_split(rows, counts, mask)` call.
  class Splitter
    def initialize(columns:, labels:, num_classes:, schema:, criterion:, min_samples_leaf:)
      @columns = columns
      @labels = labels
      @num_classes = num_classes
      @schema = schema
      @criterion = criterion
      @min_samples_leaf = min_samples_leaf
      @use_gini = criterion == :gini
      @n_log2_n = @use_gini ? nil : Impurity.build_n_log2_n(labels.length)
    end

    def best_split(rows, counts, discrete_mask)
      total = rows.length
      parent_impurity = @use_gini ? Impurity.gini_from_counts(counts, total) : Impurity.entropy_from_counts(counts, total, @n_log2_n)

      candidates = @schema.column_types.each_with_index.filter_map do |col_type, col|
        if col_type == :continuous
          evaluate_continuous(col, rows, counts, parent_impurity)
        elsif discrete_mask[col]
          evaluate_discrete(col, rows, parent_impurity)
        end
      end
      return nil if candidates.empty?

      select_winner(candidates)
    end

    # Single-pass O(N) categorical evaluator using sparse per-bucket Hash counts.
    def evaluate_discrete(col_index, rows, parent_impurity)
      total = rows.length
      return nil if total < 2 * @min_samples_leaf

      col_values = @columns[col_index]
      buckets = {}
      rows.each do |rid|
        hist = (buckets[col_values[rid]] ||= Hash.new(0))
        hist[@labels[rid]] += 1
      end
      return nil if buckets.size < 2

      weighted_impurity = 0.0
      sum_b_log_b = 0.0

      buckets.each_value do |hist|
        b_total = 0
        stat = 0.0
        hist.each_value do |c|
          b_total += c
          stat += @use_gini ? (c * c) : @n_log2_n[c]
        end
        return nil if b_total < @min_samples_leaf

        if @use_gini
          weighted_impurity += b_total - (stat / b_total)
        else
          b_log_b = @n_log2_n[b_total]
          sum_b_log_b += b_log_b
          weighted_impurity += b_log_b - stat
        end
      end

      build_candidate(col_index, false, nil, total, parent_impurity, weighted_impurity, sum_b_log_b)
    end

    # O(N log N) sort + O(N) single linear sweep with O(1) incremental updates.
    # Within a continuous column, `:gain_ratio` selects thresholds by `info_gain`
    # (Quinlan 1996) so near-zero tail `split_info` cannot favor 1-row outliers.
    def evaluate_continuous(col_index, rows, parent_counts, parent_impurity)
      total = rows.length
      return nil if total < 2 * @min_samples_leaf

      col_values = @columns[col_index]
      sorted = rows.sort_by { |rid| col_values[rid] }
      return nil unless col_values[sorted[0]] < col_values[sorted[total - 1]]

      labels = @labels
      use_gini = @use_gini
      n_log2_n = @n_log2_n
      min_leaf = @min_samples_leaf
      tol = Impurity::ZERO_TOLERANCE

      left_counts = Array.new(@num_classes, 0)
      right_counts = parent_counts.dup
      total_f = total.to_f

      left_stat = 0.0
      right_stat = use_gini ? right_counts.sum(0.0) { |c| c * c } : right_counts.sum(0.0) { |c| n_log2_n[c] }

      best_score = -1.0
      best_left_n = 0
      best_a = nil
      best_b = nil

      # Hoisted locals keep inner-loop pointers in CPU registers across C float calls
      # without reloading `@ivars` from `self`, and inline zero-clamping avoids per-cut sends.
      i = 0
      last_cut = total - min_leaf
      while i < last_cut
        rid = sorted[i]
        y = labels[rid]
        lc = left_counts[y]
        rc = right_counts[y]
        left_counts[y] = lc + 1
        right_counts[y] = rc - 1

        if use_gini
          left_stat += (2 * lc) + 1
          right_stat -= (2 * rc) - 1
        else
          left_stat += n_log2_n[lc + 1] - n_log2_n[lc]
          right_stat += n_log2_n[rc - 1] - n_log2_n[rc]
        end

        left_n = i + 1
        if left_n >= min_leaf
          v_curr = col_values[rid]
          v_next = col_values[sorted[left_n]]
          if v_curr < v_next
            right_n = total - left_n
            weighted = if use_gini
              total_f - (left_stat / left_n) - (right_stat / right_n)
            else
              (n_log2_n[left_n] - left_stat) + (n_log2_n[right_n] - right_stat)
            end
            score = parent_impurity - (weighted / total_f)
            score = 0.0 if score > -tol && score < tol

            if score > best_score
              best_score = score
              best_left_n = left_n
              best_a = v_curr
              best_b = v_next
            end
          end
        end

        i += 1
      end

      return nil unless best_a

      threshold = Impurity.safe_midpoint(best_a, best_b)
      return Impurity::Candidate.new(col_index, true, threshold, best_score, 0.0, 0.0) if @use_gini
      return Impurity::Candidate.new(col_index, true, threshold, best_score, best_score, 0.0) unless @criterion == :gain_ratio

      right_n = total - best_left_n
      si = Impurity.clamp_zero((@n_log2_n[total] - @n_log2_n[best_left_n] - @n_log2_n[right_n]) / total_f)
      return nil if si <= 0.0

      Impurity::Candidate.new(col_index, true, threshold, best_score <= 0.0 ? 0.0 : best_score / si, best_score, si)
    end

    private

    def build_candidate(col_index, continuous, threshold, total, parent_impurity, weighted_impurity, sum_b_log_b)
      gain = Impurity.clamp_zero(parent_impurity - (weighted_impurity / total))
      return Impurity::Candidate.new(col_index, continuous, threshold, gain, 0.0, 0.0) if @use_gini
      return Impurity::Candidate.new(col_index, continuous, threshold, gain, gain, 0.0) unless @criterion == :gain_ratio

      si = Impurity.clamp_zero((@n_log2_n[total] - sum_b_log_b) / total)
      return nil if si <= 0.0

      Impurity::Candidate.new(col_index, continuous, threshold, gain <= 0.0 ? 0.0 : gain / si, gain, si)
    end

    # Applies Quinlan's C4.5 above-average `info_gain` filter for `:gain_ratio`
    # and breaks ties deterministically by earliest column declaration order.
    def select_winner(candidates)
      pool = candidates
      if @criterion == :gain_ratio && candidates.length > 1 && candidates.any? { |c| c.info_gain > 0.0 }
        mean_ig = (candidates.sum(0.0, &:info_gain) / candidates.length) - Impurity::ZERO_TOLERANCE
        filtered = candidates.select { |c| c.info_gain >= mean_ig }
        pool = filtered unless filtered.empty?
      end

      pool.reduce { |best, cand| cand.gain > best.gain + Impurity::ZERO_TOLERANCE ? cand : best }
    end
  end
end
