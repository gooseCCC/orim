#pragma once

#include <string>

#include "orim/graph.hpp"

namespace orim {

Graph load_graph_from_txt(const std::string& txt_path);
void save_graph_to_binary(const Graph& graph, const std::string& bin_path);
Graph load_graph_from_binary(const std::string& bin_path);

}  // namespace orim
