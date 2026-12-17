// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "cli_parser.hpp"

#include <litnicelm_utils/parse_utils.hpp>
#include <train_mode.hpp>

#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using parse_utils::parse_f32_or_throw;
using parse_utils::parse_u32_or_throw;

void set_probe_flag_or_throw(const std::string &token, Command &cmd) {
  if (token == "embeddings") {
    cmd.runtime_flags.probe.embeddings = true;
    return;
  }
  if (token == "output_head") {
    cmd.runtime_flags.probe.output_head = true;
    return;
  }
  if (token == "loss") {
    cmd.runtime_flags.probe.loss = true;
    return;
  }
  if (token == "backward") {
    cmd.runtime_flags.probe.backward = true;
    return;
  }
  if (token == "attention") {
    cmd.runtime_flags.probe.attention = true;
    return;
  }
  if (token == "ffn") {
    cmd.runtime_flags.probe.ffn = true;
    return;
  }
  if (token == "layernorm") {
    cmd.runtime_flags.probe.layernorm = true;
    return;
  }
  throw std::runtime_error("unknown probe selector: " + token);
}

void parse_probe_list_or_throw(const std::string &value, Command &cmd) {
  std::stringstream ss(value);
  std::string token;
  bool saw_any = false;
  while (std::getline(ss, token, ',')) {
    if (token.empty()) {
      continue;
    }
    saw_any = true;
    set_probe_flag_or_throw(token, cmd);
  }
  if (!saw_any) {
    throw std::runtime_error("--probe requires a non-empty selector list");
  }
}

// Flags that duplicated the train mode: each is an error naming its
// replacement.
void reject_removed_train_flag(const std::string &arg) {
  if (arg == "--incremental" || arg == "--no-incremental" ||
      arg.rfind("--incremental=", 0) == 0) {
    throw std::runtime_error(
        arg + " was removed: choose the mode on the command line, e.g. "
              "\"litnicelm train resume --config <file.yaml>\" to continue the latest "
              "checkpoint, or train fresh_new|fresh_overwrite to start over");
  }
  if (arg == "--resave_checkpoint" || arg.rfind("--resave_checkpoint=", 0) == 0) {
    throw std::runtime_error(
        arg + " was removed: use \"litnicelm train resave_resume|resave_init_from "
              "--config <file.yaml> --resave <path>\"");
  }
}

void parse_train_args(const std::vector<std::string> &args, Command &cmd) {
  std::vector<std::string> positional;
  positional.reserve(args.size());
  // Flags given that only matter when training runs.
  std::vector<std::string> training_flags;

  for (size_t i = 0; i < args.size(); ++i) {
    const std::string &arg = args[i];
    reject_removed_train_flag(arg);
    if (arg == "--resave") {
      if (i + 1 >= args.size()) {
        throw std::runtime_error("--resave requires a path");
      }
      cmd.resave_path = args[++i];
      continue;
    }
    constexpr const char *kResavePrefix = "--resave=";
    if (arg.rfind(kResavePrefix, 0) == 0) {
      cmd.resave_path = arg.substr(std::string(kResavePrefix).size());
      if (cmd.resave_path.empty()) {
        throw std::runtime_error("--resave requires a path");
      }
      continue;
    }
    if (arg.rfind("--", 0) == 0) {
      training_flags.push_back(arg.substr(0, arg.find('=')));
    }
    if (arg == "--do-probe") {
      cmd.runtime_flags.probe.embeddings = true;
      cmd.runtime_flags.probe.output_head = true;
      cmd.runtime_flags.probe.loss = true;
      cmd.runtime_flags.probe.backward = true;
      cmd.runtime_flags.probe.attention = true;
      cmd.runtime_flags.probe.ffn = true;
      cmd.runtime_flags.probe.layernorm = true;
      continue;
    }
    if (arg == "--probe") {
      if (i + 1 >= args.size()) {
        throw std::runtime_error("--probe requires a selector list");
      }
      parse_probe_list_or_throw(args[++i], cmd);
      continue;
    }
    constexpr const char *kProbePrefix = "--probe=";
    if (arg.rfind(kProbePrefix, 0) == 0) {
      parse_probe_list_or_throw(arg.substr(std::string(kProbePrefix).size()), cmd);
      continue;
    }
    if (arg == "--logit" || arg == "--logits") {
      cmd.runtime_flags.logit = true;
      continue;
    }
    if (arg == "--epochs") {
      if (i + 1 >= args.size()) {
        throw std::runtime_error("--epochs requires a value");
      }
      cmd.num_epochs_override = parse_u32_or_throw(args[++i], "--epochs");
      continue;
    }
    if (arg == "--stop_after_epoch") {
      if (i + 1 >= args.size()) {
        throw std::runtime_error("--stop_after_epoch requires a value");
      }
      cmd.stop_after_epoch = parse_u32_or_throw(args[++i], "--stop_after_epoch");
      continue;
    }
    constexpr const char *kStopAfterEpochPrefix = "--stop_after_epoch=";
    if (arg.rfind(kStopAfterEpochPrefix, 0) == 0) {
      cmd.stop_after_epoch = parse_u32_or_throw(
          arg.substr(std::string(kStopAfterEpochPrefix).size()), "--stop_after_epoch");
      continue;
    }
    constexpr const char *kEpochPrefix = "--epochs=";
    if (arg.rfind(kEpochPrefix, 0) == 0) {
      cmd.num_epochs_override =
          parse_u32_or_throw(arg.substr(std::string(kEpochPrefix).size()), "--epochs");
      continue;
    }
    if (arg == "--epoch_report_every") {
      if (i + 1 >= args.size()) {
        throw std::runtime_error("--epoch_report_every requires a value");
      }
      cmd.runtime_flags.epoch_report_every =
          parse_u32_or_throw(args[++i], "--epoch_report_every");
      if (cmd.runtime_flags.epoch_report_every == 0) {
        throw std::runtime_error("--epoch_report_every must be >= 1");
      }
      continue;
    }
    constexpr const char *kEpochReportEveryPrefix = "--epoch_report_every=";
    if (arg.rfind(kEpochReportEveryPrefix, 0) == 0) {
      cmd.runtime_flags.epoch_report_every = parse_u32_or_throw(
          arg.substr(std::string(kEpochReportEveryPrefix).size()),
          "--epoch_report_every");
      if (cmd.runtime_flags.epoch_report_every == 0) {
        throw std::runtime_error("--epoch_report_every must be >= 1");
      }
      continue;
    }
    if (arg.rfind("--", 0) == 0) {
      throw std::runtime_error("Unknown flag: " + arg);
    }
    positional.push_back(arg);
  }

  if (positional.size() > 2) {
    throw std::runtime_error(
        "Too many train arguments. Usage: ./build/litnicelm train <mode> --config <config.yaml> "
        "[train_seq_len] [batch_size] [--probe a,b] [--epochs N] [--stop_after_epoch N] [--logit] "
        "[--epoch_report_every N]");
  }
  const std::string mode = train_mode::name(cmd.train_mode);
  if (train_mode::is_resave(cmd.train_mode)) {
    if (cmd.resave_path.empty()) {
      throw std::runtime_error("train " + mode + " requires --resave <path>");
    }
    // A resave trains nothing: a flag that shapes training would be ignored.
    if (!training_flags.empty() || !positional.empty()) {
      throw std::runtime_error(
          "train " + mode + " trains nothing, so it takes no " +
          (training_flags.empty() ? "train_seq_len/batch_size" : training_flags.front()) +
          "; it accepts only --config, --log-config and --resave <path>");
    }
  } else if (!cmd.resave_path.empty()) {
    throw std::runtime_error("--resave is only for train resave_resume and train "
                             "resave_init_from, not train " + mode);
  }
  if (!positional.empty()) {
    cmd.train_seq_len_override = parse_u32_or_throw(positional[0], "train_seq_len");
  }
  if (positional.size() > 1) {
    cmd.batch_size_override = parse_u32_or_throw(positional[1], "batch_size");
  }
}

void parse_infer_args(const std::vector<std::string> &args, Command &cmd,
                      bool allow_prompt_positional) {
  std::vector<std::string> positional;
  positional.reserve(args.size());

  for (size_t i = 0; i < args.size(); ++i) {
    const std::string &arg = args[i];
    if (arg == "--prompt") {
      if (i + 1 >= args.size()) {
        throw std::runtime_error("--prompt requires a value");
      }
      cmd.has_prompt_override = true;
      cmd.prompt = args[++i];
      continue;
    }
    constexpr const char *kPromptPrefix = "--prompt=";
    if (arg.rfind(kPromptPrefix, 0) == 0) {
      cmd.has_prompt_override = true;
      cmd.prompt = arg.substr(std::string(kPromptPrefix).size());
      continue;
    }
    if (arg == "--max_new") {
      if (i + 1 >= args.size()) {
        throw std::runtime_error("--max_new requires a value");
      }
      cmd.has_max_new_override = true;
      cmd.max_new_override = parse_u32_or_throw(args[++i], "--max_new");
      continue;
    }
    constexpr const char *kMaxNewPrefix = "--max_new=";
    if (arg.rfind(kMaxNewPrefix, 0) == 0) {
      cmd.has_max_new_override = true;
      cmd.max_new_override =
          parse_u32_or_throw(arg.substr(std::string(kMaxNewPrefix).size()),
                             "--max_new");
      continue;
    }
    if (arg == "--temp") {
      if (i + 1 >= args.size()) {
        throw std::runtime_error("--temp requires a value");
      }
      cmd.has_temp_override = true;
      cmd.temp_override = parse_f32_or_throw(args[++i], "--temp");
      continue;
    }
    constexpr const char *kTempPrefix = "--temp=";
    if (arg.rfind(kTempPrefix, 0) == 0) {
      cmd.has_temp_override = true;
      cmd.temp_override =
          parse_f32_or_throw(arg.substr(std::string(kTempPrefix).size()),
                             "--temp");
      continue;
    }
    if (arg == "--top_k") {
      if (i + 1 >= args.size()) {
        throw std::runtime_error("--top_k requires a value");
      }
      cmd.has_top_k_override = true;
      cmd.top_k_override = parse_u32_or_throw(args[++i], "--top_k");
      continue;
    }
    constexpr const char *kTopKPrefix = "--top_k=";
    if (arg.rfind(kTopKPrefix, 0) == 0) {
      cmd.has_top_k_override = true;
      cmd.top_k_override =
          parse_u32_or_throw(arg.substr(std::string(kTopKPrefix).size()),
                             "--top_k");
      continue;
    }
    if (arg == "--top_p") {
      if (i + 1 >= args.size()) {
        throw std::runtime_error("--top_p requires a value");
      }
      cmd.has_top_p_override = true;
      cmd.top_p_override = parse_f32_or_throw(args[++i], "--top_p");
      continue;
    }
    constexpr const char *kTopPPrefix = "--top_p=";
    if (arg.rfind(kTopPPrefix, 0) == 0) {
      cmd.has_top_p_override = true;
      cmd.top_p_override =
          parse_f32_or_throw(arg.substr(std::string(kTopPPrefix).size()),
                             "--top_p");
      continue;
    }
    if (arg == "--seed") {
      if (i + 1 >= args.size()) {
        throw std::runtime_error("--seed requires a value");
      }
      cmd.has_seed_override = true;
      cmd.seed_override = parse_u32_or_throw(args[++i], "--seed");
      continue;
    }
    constexpr const char *kSeedPrefix = "--seed=";
    if (arg.rfind(kSeedPrefix, 0) == 0) {
      cmd.has_seed_override = true;
      cmd.seed_override =
          parse_u32_or_throw(arg.substr(std::string(kSeedPrefix).size()),
                             "--seed");
      continue;
    }
    if (arg.rfind("--", 0) == 0) {
      throw std::runtime_error("Unknown flag: " + arg);
    }
    positional.push_back(arg);
  }

  if (!allow_prompt_positional) {
    if (!positional.empty()) {
      throw std::runtime_error("This target does not accept positional arguments");
    }
    return;
  }
  if (positional.size() > 1) {
    throw std::runtime_error("infer/inspect accepts at most one positional prompt argument");
  }
  if (!positional.empty()) {
    if (cmd.has_prompt_override) {
      throw std::runtime_error("Use either --prompt or one positional prompt, not both");
    }
    cmd.has_prompt_override = true;
    cmd.prompt = positional[0];
  }
}
// infer_batch --prompts_file <path> --out <path> [--stop TEXT] plus the
// sampling flags of infer (no prompt).
void parse_infer_batch_args(const std::vector<std::string> &args, Command &cmd) {
  std::vector<std::string> rest;
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string &arg = args[i];
    std::string *field = nullptr;
    std::string flag;
    for (const char *f : {"--prompts_file", "--out", "--stop"}) {
      if (arg == f || arg.rfind(std::string(f) + "=", 0) == 0) {
        flag = f;
        field = flag == "--prompts_file" ? &cmd.batch_prompts_file
                : flag == "--out"        ? &cmd.batch_out_file
                                         : &cmd.batch_stop;
        break;
      }
    }
    if (field == nullptr) {
      rest.push_back(arg);
      continue;
    }
    if (arg == flag) {
      if (i + 1 >= args.size()) {
        throw std::runtime_error(flag + " requires a value");
      }
      *field = args[++i];
    } else {
      *field = arg.substr(flag.size() + 1);
    }
  }
  parse_infer_args(rest, cmd, /*allow_prompt_positional=*/false);
  if (cmd.has_prompt_override) {
    throw std::runtime_error("infer_batch takes prompts from --prompts_file, not --prompt");
  }
  if (cmd.batch_prompts_file.empty() || cmd.batch_out_file.empty()) {
    throw std::runtime_error("infer_batch requires --prompts_file <path> and --out <path>");
  }
}

// export --out <dir> [--checkpoint <path>]
void parse_export_args(const std::vector<std::string> &args, Command &cmd) {
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string &arg = args[i];
    std::string *field = nullptr;
    std::string name;
    for (const char *flag : {"--out", "--checkpoint"}) {
      const std::string f = flag;
      field = f == "--out" ? &cmd.export_out_dir : &cmd.export_checkpoint;
      if (arg == f) {
        if (i + 1 >= args.size()) {
          throw std::runtime_error(f + " requires a value");
        }
        *field = args[++i];
        name = f;
        break;
      }
      if (arg.rfind(f + "=", 0) == 0) {
        *field = arg.substr(f.size() + 1);
        name = f;
        break;
      }
    }
    if (name.empty()) {
      throw std::runtime_error("export: unknown argument " + arg +
                               ". Usage: ./build/litnicelm export --config <config.yaml> "
                               "--out <dir> [--checkpoint <path>]");
    }
  }
  if (cmd.export_out_dir.empty()) {
    throw std::runtime_error("export requires --out <dir>");
  }
}

// capture --prompts_file <path> --layers SPEC --positions SPEC --out <dir>
// [--checkpoint <path>] [--override_file <path>] [--logits_top_k K]
void parse_capture_args(const std::vector<std::string> &args, Command &cmd) {
  std::string top_k;
  const std::vector<std::pair<std::string, std::string *>> flags = {
      {"--prompts_file", &cmd.capture_prompts_file},
      {"--layers", &cmd.capture_layers},
      {"--positions", &cmd.capture_positions},
      {"--out", &cmd.capture_out_dir},
      {"--checkpoint", &cmd.capture_checkpoint},
      {"--override_file", &cmd.capture_override_file},
      {"--logits_top_k", &top_k}};
  const std::string usage =
      ". Usage: ./build/litnicelm capture --config <config.yaml> --prompts_file <path> "
      "--layers SPEC --positions SPEC --out <dir> [--checkpoint <path>] "
      "[--override_file <path>] [--logits_top_k K]";
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string &arg = args[i];
    std::string *field = nullptr;
    for (const auto &[f, target] : flags) {
      if (arg == f) {
        if (i + 1 >= args.size()) {
          throw std::runtime_error(f + " requires a value");
        }
        field = target;
        *field = args[++i];
        break;
      }
      if (arg.rfind(f + "=", 0) == 0) {
        field = target;
        *field = arg.substr(f.size() + 1);
        break;
      }
    }
    if (field == nullptr) {
      throw std::runtime_error("capture: unknown argument " + arg + usage);
    }
  }
  if (cmd.capture_prompts_file.empty() || cmd.capture_layers.empty() ||
      cmd.capture_positions.empty() || cmd.capture_out_dir.empty()) {
    throw std::runtime_error(
        "capture requires --prompts_file, --layers, --positions and --out" + usage);
  }
  if (!top_k.empty()) {
    size_t used = 0;
    unsigned long v = 0;
    try {
      v = std::stoul(top_k, &used);
    } catch (const std::exception &) {
      used = 0;
    }
    if (used != top_k.size() || v == 0 || top_k[0] == '-') {
      throw std::runtime_error("--logits_top_k must be a positive integer, got " + top_k);
    }
    cmd.capture_logits_top_k = static_cast<uint32_t>(v);
  }
}

} // namespace

bool CliParser::wants_help(int argc, char **argv) {
  return argc > 1 &&
         (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h");
}

std::string CliParser::usage_text() {
  std::ostringstream oss;
  oss << "Usage:\n"
      << "  Train (the mode is required; nothing falls back to another mode):\n"
      << "    ./build/litnicelm train <mode> --config <config.yaml> [train_seq_len] "
         "[batch_size] [--probe embeddings,output_head|--do-probe] [--epochs N|--epochs=N] "
         "[--stop_after_epoch N] [--logit] "
         "[--epoch_report_every N|--epoch_report_every=N]\n"
      << "    modes:\n"
      << "      fresh_new            random init; fails if checkpoint.latest or .best exists\n"
      << "      fresh_overwrite      random init; replaces this run's own latest and best\n"
      << "      resume               continue checkpoint.latest; fails if it is missing or "
         "unreadable\n"
      << "      init_from_new        weights from checkpoint.source; fails if "
         "checkpoint.latest or .best exists\n"
      << "      init_from_overwrite  weights from checkpoint.source; replaces this run's own "
         "latest and best\n"
      << "      dry_run              random init, training.num_epochs_dry_run epochs, writes "
         "no checkpoint\n"
      << "  Write the state a mode loads, training nothing (for tests):\n"
      << "    ./build/litnicelm train resave_resume|resave_init_from --config <config.yaml> "
         "--resave <path>\n"
      << "  Inference:\n"
      << "    ./build/litnicelm infer --config <config.yaml> "
         "[--prompt TEXT] [--max_new N] [--temp X] [--top_k K] [--top_p P] [--seed N]\n"
      << "  Inspect next-token distribution:\n"
      << "    ./build/litnicelm inspect --config <config.yaml> "
         "[--prompt TEXT] [--max_new N] [--temp X] [--top_k K] [--top_p P] [--seed N]\n"
      << "  Interactive inference:\n"
      << "    ./build/litnicelm inferloop --config <config.yaml>\n"
      << "  Batch inference (one model load; one prompt per line, \\n \\t \\r \\\\ "
         "escapes; one continuation per line, same escapes; --stop ends a\n"
         "  continuation where it first contains TEXT, written escaped):\n"
      << "    ./build/litnicelm infer_batch --config <config.yaml> --prompts_file <path> "
         "--out <path> [--stop TEXT] [--max_new N] [--temp X] [--top_k K] [--top_p P] "
         "[--seed N]\n"
      << "  Export to a Hugging Face model directory:\n"
      << "    ./build/litnicelm export --config <config.yaml> --out <dir> "
         "[--checkpoint <path>]\n"
      << "  Capture (and override) the residual stream, full-prompt forward only "
         "(docs/HOOKS.md):\n"
      << "    ./build/litnicelm capture --config <config.yaml> --prompts_file <path> "
         "--layers 0-8|all --positions -1[,...] --out <dir> [--checkpoint <path>] "
         "[--override_file <path>] [--logits_top_k K]\n"
      << "  List model algorithm variants and presets:\n"
      << "    ./build/litnicelm list_variants\n"
      << "  Train tokenizer artifacts:\n"
      << "    ./build/litnicelm tokenizer_training --config <config.yaml>\n"
      << "    ./build/litnicelm --tokenizer_training --config <config.yaml>\n"
      << "  Tokenize corpus:\n"
      << "    ./build/litnicelm encode --config <config.yaml>\n"
      << "    ./build/litnicelm --encode --config <config.yaml>\n"
      << "    ./build/litnicelm --tokenize --config <config.yaml>\n"
      << "  Help:\n"
      << "    ./build/litnicelm --help\n"
      << "  Every command except list_variants and --help also takes\n"
      << "    [--log-config <logging.yaml>]  (default: LITNICELM_LOG_CONFIG, then "
         "./conf/logging.yaml)\n"
      << "  Environment:\n"
      << "    LITNICELM_WORK_ROOT  required: directory for datasets, checkpoints, logs and "
         "run records (docs/FOLDERS.md)\n"
      << "    LITNICELM_LOG_CONFIG logging configuration file\n";
  return oss.str();
}

std::string CliParser::target_name(Command::Target target) {
  switch (target) {
  case Command::Target::TRAIN:
    return "train";
  case Command::Target::TOKENIZER_TRAINING:
    return "tokenizer_training";
  case Command::Target::TOKENIZE:
    return "encode";
  case Command::Target::INFER:
    return "infer";
  case Command::Target::INSPECT:
    return "inspect";
  case Command::Target::INFERLOOP:
    return "inferloop";
  case Command::Target::INFER_BATCH:
    return "infer_batch";
  case Command::Target::CAPTURE:
    return "capture";
  case Command::Target::EXPORT:
    return "export";
  case Command::Target::LIST_VARIANTS:
    return "list_variants";
  }
  return "run";
}

Command CliParser::parse(int argc, char **argv) {
  Command cmd{};
  cmd.target = Command::Target::TRAIN;
  cmd.config_path.clear();
  cmd.log_config_path.clear();
  cmd.train_seq_len_override = 0;
  cmd.batch_size_override = 0;
  cmd.train_mode = TrainMode::None;
  cmd.runtime_flags.probe.embeddings = false;
  cmd.runtime_flags.probe.output_head = false;
  cmd.runtime_flags.probe.loss = false;
  cmd.runtime_flags.probe.backward = false;
  cmd.runtime_flags.probe.attention = false;
  cmd.runtime_flags.probe.ffn = false;
  cmd.runtime_flags.probe.layernorm = false;
  cmd.runtime_flags.logit = false;
  cmd.runtime_flags.epoch_report_every = 0;
  cmd.num_epochs_override = 0;
  cmd.stop_after_epoch = 0;
  cmd.resave_path.clear();
  cmd.has_prompt_override = false;
  cmd.prompt.clear();
  cmd.has_max_new_override = false;
  cmd.max_new_override = 0;
  cmd.has_temp_override = false;
  cmd.temp_override = 0.0f;
  cmd.has_top_k_override = false;
  cmd.top_k_override = 0;
  cmd.has_top_p_override = false;
  cmd.top_p_override = 0.0f;
  cmd.has_seed_override = false;
  cmd.seed_override = 0;
  cmd.export_out_dir.clear();
  cmd.export_checkpoint.clear();
  cmd.batch_prompts_file.clear();
  cmd.batch_out_file.clear();
  cmd.batch_stop.clear();
  cmd.capture_checkpoint.clear();
  cmd.capture_prompts_file.clear();
  cmd.capture_layers.clear();
  cmd.capture_positions.clear();
  cmd.capture_override_file.clear();
  cmd.capture_out_dir.clear();
  cmd.capture_logits_top_k = 10;

  size_t arg_start = 1;
  bool has_target = false;
  if (argc > 1) {
    const std::string candidate = argv[1];
    has_target = true;
    if (candidate == "tokenizer_training") {
      cmd.target = Command::Target::TOKENIZER_TRAINING;
      arg_start = 2;
    } else if (candidate == "--tokenizer_training" ||
               candidate == "--tokenizer_trainig") {
      cmd.target = Command::Target::TOKENIZER_TRAINING;
      arg_start = 2;
    } else if (candidate == "encode" || candidate == "--encode" ||
               candidate == "--tokenize") {
      cmd.target = Command::Target::TOKENIZE;
      arg_start = 2;
    } else if (candidate == "infer") {
      cmd.target = Command::Target::INFER;
      arg_start = 2;
    } else if (candidate == "inspect") {
      cmd.target = Command::Target::INSPECT;
      arg_start = 2;
    } else if (candidate == "inferloop") {
      cmd.target = Command::Target::INFERLOOP;
      arg_start = 2;
    } else if (candidate == "infer_batch") {
      cmd.target = Command::Target::INFER_BATCH;
      arg_start = 2;
    } else if (candidate == "export") {
      cmd.target = Command::Target::EXPORT;
      arg_start = 2;
    } else if (candidate == "capture") {
      cmd.target = Command::Target::CAPTURE;
      arg_start = 2;
    } else if (candidate == "dry_run" || candidate == "--dry_run") {
      throw std::runtime_error(candidate + " was removed: use \"litnicelm train dry_run "
                                           "--config <file.yaml>\"");
    } else if (candidate == "train" || candidate == "--train") {
      cmd.target = Command::Target::TRAIN;
      arg_start = 2;
    } else if (candidate == "list_variants") {
      cmd.target = Command::Target::LIST_VARIANTS;
      arg_start = 2;
    } else {
      has_target = false;
    }
  }
  if (!has_target) {
    throw std::runtime_error(
        "a command is required, e.g. \"litnicelm train <mode> --config <file.yaml>\" "
        "with mode " + train_mode::list() + " (see --help)");
  }
  if (cmd.target == Command::Target::TRAIN) {
    // Removed flags first, so they name their replacement wherever they stand.
    for (size_t i = arg_start; i < static_cast<size_t>(argc); ++i) {
      reject_removed_train_flag(argv[i]);
    }
    std::string mode = arg_start < static_cast<size_t>(argc) ? argv[arg_start] : "";
    if (mode.rfind("-", 0) == 0) {
      mode.clear();  // a flag: the mode is missing
    }
    cmd.train_mode = train_mode::parse(mode);
    if (cmd.train_mode == TrainMode::None) {
      throw std::runtime_error(
          (mode.empty() ? std::string("train needs a mode")
                        : "train: \"" + mode + "\" is not a mode") +
          ": litnicelm train <mode> --config <file.yaml>, with mode one of " +
          train_mode::list());
    }
    ++arg_start;
  }

  std::vector<std::string> args;
  for (size_t i = arg_start; i < static_cast<size_t>(argc); ++i) {
    const std::string arg = argv[i];
    if (arg == "--config") {
      if (i + 1 >= static_cast<size_t>(argc)) {
        throw std::runtime_error("--config requires a yaml path");
      }
      cmd.config_path = argv[++i];
      continue;
    }
    constexpr const char *kConfigPrefix = "--config=";
    if (arg.rfind(kConfigPrefix, 0) == 0) {
      cmd.config_path = arg.substr(std::string(kConfigPrefix).size());
      continue;
    }
    if (arg == "--log-config") {
      if (i + 1 >= static_cast<size_t>(argc)) {
        throw std::runtime_error("--log-config requires a yaml path");
      }
      cmd.log_config_path = argv[++i];
      continue;
    }
    constexpr const char *kLogConfigPrefix = "--log-config=";
    if (arg.rfind(kLogConfigPrefix, 0) == 0) {
      cmd.log_config_path = arg.substr(std::string(kLogConfigPrefix).size());
      continue;
    }
    args.push_back(arg);
  }

  switch (cmd.target) {
  case Command::Target::TOKENIZER_TRAINING:
  case Command::Target::TOKENIZE:
  case Command::Target::LIST_VARIANTS:
    if (!args.empty()) {
      throw std::runtime_error("This target does not accept positional arguments");
    }
    break;
  case Command::Target::INFER:
  case Command::Target::INSPECT:
    parse_infer_args(args, cmd, /*allow_prompt_positional=*/true);
    break;
  case Command::Target::INFERLOOP:
    parse_infer_args(args, cmd, /*allow_prompt_positional=*/false);
    break;
  case Command::Target::INFER_BATCH:
    parse_infer_batch_args(args, cmd);
    break;
  case Command::Target::EXPORT:
    parse_export_args(args, cmd);
    break;
  case Command::Target::CAPTURE:
    parse_capture_args(args, cmd);
    break;
  case Command::Target::TRAIN:
    parse_train_args(args, cmd);
    break;
  }

  return cmd;
}
