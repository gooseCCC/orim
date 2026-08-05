#pragma once

#include <string>
#include <vector>

#include "orim/types.hpp"

namespace orim {

SamplePlan build_sample_plan(NodeCount n, const RILSConfig& cfg, double chi_pol);
SamplePlan build_linear_sample_plan(
    NodeCount n,
    const RILSConfig& cfg,
    double max_abs_node_weight);
SampleCount n_sigma_t(const SamplePlan& plan, RoundId t);
SampleCount n_phi_t(const SamplePlan& plan, RoundId t);
double delta_t(const RILSConfig& cfg, NodeCount n, RoundId T_max);

AppConfig parse_app_config_or_throw(const std::vector<std::string>& args);
void validate_app_config_or_throw(const AppConfig& cfg);

std::string build_dataset_bin_path(const std::string& dataset_root, const std::string& dataset_name);
std::string build_dataset_opinion_path(const std::string& dataset_root, const std::string& dataset_name);

}  // namespace orim
