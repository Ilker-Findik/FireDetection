#include "fire/model_meta.h"

#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace fire {

ModelMeta load_model_meta(const std::string& engine_path) {
    const std::string path = engine_path + ".json";
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path + " (written by scripts/build_engines.py)");
    const nlohmann::json j = nlohmann::json::parse(f);
    ModelMeta m;
    for (const auto& [k, v] : j.at("names").items()) m.names[std::stoi(k)] = v.get<std::string>();
    if (m.names.empty()) throw std::runtime_error(path + ": no class names");
    m.onnx = j.value("onnx", "");
    return m;
}

int class_id(const ModelMeta& m, const std::string& name) {
    for (const auto& [id, n] : m.names)
        if (n == name) return id;
    return -1;
}

}  // namespace fire
