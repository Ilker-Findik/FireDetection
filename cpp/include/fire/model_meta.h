#pragma once

#include <map>
#include <string>

namespace fire {

// Class names of a model, read from "<engine>.json", which scripts/build_engines.py writes from
// the Ultralytics metadata in the ONNX file. Class ids are never hard-coded.
struct ModelMeta {
    std::map<int, std::string> names;
    std::string onnx;  // ONNX file the engine was built from
};

ModelMeta load_model_meta(const std::string& engine_path);

// Id of the class with the given name, or -1.
int class_id(const ModelMeta& m, const std::string& name);

}  // namespace fire
