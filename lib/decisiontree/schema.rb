# frozen_string_literal: true

module DecisionTree
  # Encapsulates a dataset's feature names, column offsets, and discrete/continuous
  # types so trees, rules, and ensembles never juggle parallel metadata arrays.
  class Schema
    TREE_OPTIONS = %i[criterion max_depth min_samples_leaf].freeze
    COLUMN_TYPES = %i[discrete continuous].freeze

    attr_reader :raw_attributes, :attributes, :type_spec, :column_types

    def initialize(attributes, type_spec = :discrete, data: nil)
      @raw_attributes = attributes.is_a?(Array) ? attributes.dup : attributes
      @attributes = self.class.normalize_attributes!(attributes)
      @type_spec = type_spec
      @column_types = resolve_types(type_spec, data)
      @index_by_name = @attributes.each_with_index.to_h
    end

    def size = @attributes.length
    def continuous?(col_index) = @column_types[col_index] == :continuous
    def discrete?(col_index) = @column_types[col_index] == :discrete
    def discrete_mask = @column_types.map { |t| t == :discrete }

    def index_of(attribute)
      @index_by_name.fetch(attribute) { @index_by_name[attribute.to_s] }
    end

    def type_for(attribute)
      idx = index_of(attribute)
      idx && @column_types[idx]
    end

    # Concrete per-column Hash when `@type_spec == :auto`, otherwise `@type_spec`.
    # Used by `Ruleset` and `Bagging` so holdout/bootstrap subsamples share one schema.
    def effective_type_spec
      return @type_spec unless @type_spec == :auto

      @attributes.zip(@column_types).to_h { |name, col_type| [name.to_sym, col_type] }
    end

    # Validates `data` (`width >= size + 1`, target at `row[-1]`) and transposes
    # features into column-major arrays plus integer-encoded target IDs `0...K`.
    def compile(data)
      self.class.check_rows!(data)
      min_width = size + 1
      columns = Array.new(size) { Array.new(data.length) }
      encoded_labels = Array.new(data.length)
      label_to_id = {}
      label_table = []

      data.each_with_index do |row, r_idx|
        unless row.is_a?(Array) && row.length >= min_width
          raise InvalidDataError,
                "Row #{r_idx} has width #{row.is_a?(Array) ? row.length : row.class}, expected >= #{min_width}"
        end

        @column_types.each_with_index do |col_type, c_idx|
          val = row[c_idx]
          self.class.check_continuous!(val, @attributes[c_idx], row_index: r_idx) if col_type == :continuous
          columns[c_idx][r_idx] = val
        end

        lbl = row[-1]
        encoded_labels[r_idx] = label_to_id.fetch(lbl) do
          id = label_table.length
          label_table << lbl
          label_to_id[lbl] = id
        end
      end

      [columns, encoded_labels, label_table]
    end

    def self.normalize_attributes!(attributes)
      unless attributes.is_a?(Array) && !attributes.empty?
        raise InvalidDataError, "Attributes must be a non-empty Array"
      end

      seen = {}
      attributes.map do |attr|
        norm = attr.to_s
        raise InvalidDataError, "Attribute names cannot be empty" if norm.empty?
        if seen.key?(norm)
          raise InvalidDataError,
                "Duplicate normalized attribute name #{norm.inspect} (from #{seen[norm].inspect} and #{attr.inspect})"
        end
        seen[norm] = attr
        norm
      end
    end

    def self.parse_options!(options, allowed: TREE_OPTIONS)
      raise InvalidDataError, "Options must be a Hash, got #{options.class}" unless options.is_a?(Hash)

      unknown = options.keys - allowed
      unless unknown.empty?
        raise InvalidDataError, "Unknown option(s) #{unknown.inspect} (allowed: #{allowed.inspect})"
      end

      criterion = options.fetch(:criterion, :entropy)
      unless Impurity::VALID_CRITERIA.include?(criterion)
        raise InvalidDataError,
              "Invalid criterion #{criterion.inspect} (expected one of #{Impurity::VALID_CRITERIA.inspect})"
      end

      max_depth = options[:max_depth]
      if !max_depth.nil? && !(max_depth.is_a?(Integer) && max_depth >= 1)
        raise InvalidDataError, "Option :max_depth must be nil or an Integer >= 1, got #{max_depth.inspect}"
      end

      min_samples_leaf = options.fetch(:min_samples_leaf, 1)
      unless min_samples_leaf.is_a?(Integer) && min_samples_leaf >= 1
        raise InvalidDataError, "Option :min_samples_leaf must be an Integer >= 1, got #{min_samples_leaf.inspect}"
      end

      if allowed.include?(:n_estimators) && options.key?(:n_estimators)
        n_est = options[:n_estimators]
        unless n_est.is_a?(Integer) && n_est >= 1
          raise InvalidDataError, "Option :n_estimators must be an Integer >= 1, got #{n_est.inspect}"
        end
      end

      if allowed.include?(:random) && options.key?(:random) && !options[:random].respond_to?(:rand)
        raise InvalidDataError, "Option :random must respond to #rand"
      end

      { criterion: criterion, max_depth: max_depth, min_samples_leaf: min_samples_leaf }
    end

    def self.check_rows!(data)
      raise InvalidDataError, "Training data must be an Array of rows, got #{data.class}" unless data.is_a?(Array)
    end

    def self.check_test_row!(test, min_width)
      return if test.is_a?(Array) && test.length >= min_width

      raise InvalidDataError,
            "Test instance must be an Array of at least #{min_width} elements, got #{test.is_a?(Array) ? test.length : test.class}"
    end

    def self.check_continuous!(val, attr_name, row_index: nil)
      return if val.is_a?(Numeric) && val.real? && val.finite?

      prefix = row_index ? "Row #{row_index} continuous" : "Continuous"
      raise InvalidDataError, "#{prefix} attribute '#{attr_name}' requires a finite Numeric value, got #{val.inspect}"
    end

    private

    def resolve_types(spec, data)
      case spec
      when :discrete, :continuous
        Array.new(size, spec)
      when :auto
        data.nil? || data.empty? ? Array.new(size, :discrete) : infer_types(data)
      when Hash
        resolve_hash_types(spec)
      else
        raise InvalidDataError,
              "Invalid type specification #{spec.inspect} (expected :discrete, :continuous, :auto, or Hash)"
      end
    end

    def infer_types(data)
      self.class.check_rows!(data)
      min_width = size + 1
      data.each_with_index do |row, idx|
        next if row.is_a?(Array) && row.length >= min_width

        raise InvalidDataError,
              "Row #{idx} has width #{row.is_a?(Array) ? row.length : row.class}, expected >= #{min_width}"
      end

      @attributes.each_with_index.map do |attr_name, col_idx|
        if data.all? { |row| row[col_idx].is_a?(Numeric) && row[col_idx].real? }
          data.each_with_index { |row, r_idx| self.class.check_continuous!(row[col_idx], attr_name, row_index: r_idx) }
          :continuous
        else
          :discrete
        end
      end
    end

    # Ignores extra unused keys in `type_hash` (matching v0.5.0) while rejecting
    # conflicting (`:x` vs `"x"`) or missing definitions for active attributes.
    def resolve_hash_types(type_hash)
      raw_lookup = @raw_attributes.each_with_index.to_h
      resolved = {}

      type_hash.each do |key, col_type|
        norm_key = raw_lookup.key?(key) ? @attributes[raw_lookup[key]] : key.to_s
        next unless @attributes.include?(norm_key)

        unless COLUMN_TYPES.include?(col_type)
          raise InvalidDataError, "Invalid column type #{col_type.inspect} for #{key.inspect}"
        end
        if resolved.key?(norm_key) && resolved[norm_key] != col_type
          raise InvalidDataError, "Conflicting type definitions for attribute #{norm_key.inspect}"
        end

        resolved[norm_key] = col_type
      end

      @attributes.map do |attr_name|
        resolved.fetch(attr_name) do
          raise InvalidDataError, "Missing type (:discrete or :continuous) for attribute #{attr_name.inspect}"
        end
      end
    end
  end
end
