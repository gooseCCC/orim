#pragma once

#include <string>

#include "orim/types.hpp"

namespace orim {

AlgorithmType parse_algorithm_type(const std::string& s);
RunMode parse_run_mode(const std::string& s);
PenaltyType parse_penalty_type(const std::string& s);
CascadeModel parse_cascade_model(const std::string& s);
EdgeProbMode parse_edge_prob_mode(const std::string& s);
LinearSolverBackend parse_linear_solver_backend(const std::string& s);
InitSeedMode parse_init_seed_mode(const std::string& s);

const char* to_string(AlgorithmType v);
const char* to_string(RunMode v);
const char* to_string(PenaltyType v);
const char* to_string(CascadeModel v);
const char* to_string(EdgeProbMode v);
const char* to_string(LinearSolverBackend v);
const char* to_string(InitSeedMode v);

}  // namespace orim
