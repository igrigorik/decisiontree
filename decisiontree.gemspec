# frozen_string_literal: true

require_relative "lib/decisiontree/version"

Gem::Specification.new do |s|
  s.name                  = "decisiontree"
  s.version               = DecisionTree::VERSION
  s.authors               = ["Ilya Grigorik"]
  s.email                 = ["ilya@igvita.com"]
  s.homepage              = "https://github.com/igrigorik/decisiontree"
  s.summary               = "ID3 / C4.5 / CART decision tree learning, rule pruning, and bagging in pure Ruby"
  s.description           = "Zero-dependency pure-Ruby decision tree classifier supporting discrete, continuous, and mixed datasets with Information Gain (ID3), Gain Ratio (C4.5), and Gini criteria, rule extraction/pruning, bootstrap bagging, and Graphviz DOT export."
  s.license               = "MIT"
  s.required_ruby_version = ">= 3.1"

  s.metadata = {
    "source_code_uri"       => s.homepage,
    "bug_tracker_uri"       => "#{s.homepage}/issues",
    "changelog_uri"         => "#{s.homepage}/blob/master/CHANGELOG.md",
    "rubygems_mfa_required" => "true"
  }

  s.files = Dir.chdir(__dir__) do
    Dir.glob("{lib,examples}/**/*").select { |f| File.file?(f) } +
      %w[README.md CHANGELOG.md LICENSE decisiontree.gemspec]
  end.uniq.sort
  s.require_paths = ["lib"]

  s.add_development_dependency "rake", ">= 13.0"
  s.add_development_dependency "rspec", "~> 3.13"
end
