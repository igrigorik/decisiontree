# frozen_string_literal: true

require "open3"

module DecisionTree
  # Zero-dependency Graphviz DOT emitter and argv-safe `dot` runner.
  module DotPrinter
    FORMAT_PATTERN = /\A[a-zA-Z0-9_+-]+\z/

    module_function

    def to_dot(root, default)
      lines = [
        "digraph DecisionTree {",
        '  node [fontname="Helvetica", fontsize=11];',
        '  edge [fontname="Helvetica", fontsize=10];'
      ]

      unless root
        lines << %(  n0 [shape=box, style=rounded, label="#{escape_dot(default.inspect)}"];)
        lines << "}"
        return "#{lines.join("\n")}\n"
      end

      next_id = 0
      stack = [[root, nil, nil]]

      until stack.empty?
        node, parent_id, edge = stack.pop
        id = next_id
        next_id += 1

        if node.leaf?
          lines << %(  n#{id} [shape=box, style=rounded, label="#{escape_dot(format_value(node.prediction))}"];)
        else
          lines << %(  n#{id} [shape=ellipse, label="#{escape_dot(node.attribute)}"];)
          node.each_branch_reverse { |branch, child| stack << [child, id, node.dot_edge_label(branch)] }
        end

        lines << %(  n#{parent_id} -> n#{id} [label="#{escape_dot(edge)}"];) if parent_id
      end

      lines << "}"
      "#{lines.join("\n")}\n"
    end

    def graph(root, default, filename, file_type = "png", dot_cmd: "dot")
      fmt = file_type.to_s
      raise GraphError, "Invalid graph file_type #{file_type.inspect}" unless FORMAT_PATTERN.match?(fmt)
      raise GraphError, "Graph filename must be a non-empty String" if filename.nil? || filename.to_s.empty?

      output_path = "#{filename}.#{fmt}"
      dot_source = to_dot(root, default)

      if fmt == "dot"
        File.write(output_path, dot_source)
        return true
      end

      output, status = begin
        Open3.capture2e(dot_cmd, "-T#{fmt}", "-o#{output_path}", stdin_data: dot_source)
      rescue Errno::ENOENT
        $stderr.puts "Error: Cannot generate graph — Graphviz `#{dot_cmd}` executable not found in PATH."
        $stderr.puts "       Install Graphviz (e.g. `brew install graphviz` or `apt install graphviz`), or use `tree.to_dot`."
        return false
      end

      raise GraphError, "Graphviz `#{dot_cmd}` failed (exit #{status.exitstatus}): #{output.strip}" unless status.success?

      true
    end

    def format_value(val) = val.nil? ? "nil" : val.to_s

    def escape_dot(str)
      str.to_s.gsub("\\", "\\\\\\\\").gsub('"', '\\"').gsub("\r\n", "\\n").gsub("\n", "\\n").gsub("\r", "\\n")
    end
  end
end
