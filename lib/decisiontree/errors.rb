# frozen_string_literal: true

module DecisionTree
  # Mixed into library-specific exceptions so callers can rescue either
  # `DecisionTree::Error` or standard Ruby classes such as `ArgumentError`.
  module Error; end

  class InvalidDataError < ::ArgumentError
    include Error
  end

  class GraphError < ::StandardError
    include Error
  end
end
