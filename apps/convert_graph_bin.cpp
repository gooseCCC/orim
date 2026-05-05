#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "orim/graph_io.hpp"

namespace {

void print_usage() {
    std::cout << "Usage:\n"
              << "  convert_graph_bin --input_txt <path> --output_bin <path>\n";
}

struct ConvertConfig {
    std::string input_txt;
    std::string output_bin;
};

ConvertConfig parse_convert_config_or_throw(const std::vector<std::string>& args) {
    ConvertConfig cfg{};
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string token = args[i];
        if (token.rfind("--", 0) != 0) {
            throw std::invalid_argument("Invalid token: " + token);
        }

        const std::string key = token.substr(2);
        if (i + 1 >= args.size()) {
            throw std::invalid_argument("Missing value for option: " + token);
        }
        const std::string value = args[++i];

        if (key == "input_txt") {
            cfg.input_txt = value;
        } else if (key == "output_bin") {
            cfg.output_bin = value;
        } else {
            throw std::invalid_argument("Unknown option: --" + key);
        }
    }

    if (cfg.input_txt.empty()) {
        throw std::invalid_argument("Missing required option: --input_txt");
    }
    if (cfg.output_bin.empty()) {
        throw std::invalid_argument("Missing required option: --output_bin");
    }
    return cfg;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::vector<std::string> args;
        args.reserve(static_cast<std::size_t>(argc > 0 ? argc - 1 : 0));
        for (int i = 1; i < argc; ++i) {
            args.emplace_back(argv[i]);
        }

        for (const std::string& token : args) {
            if (token == "--help" || token == "-h") {
                print_usage();
                return 0;
            }
        }

        const ConvertConfig cfg = parse_convert_config_or_throw(args);
        const orim::Graph graph = orim::load_graph_from_txt(cfg.input_txt);
        orim::save_graph_to_binary(graph, cfg.output_bin);

        std::cout << "Converted graph to binary: n=" << graph.num_nodes() << ", m=" << graph.num_edges()
                  << ", output=" << cfg.output_bin << '\n';
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }
}
