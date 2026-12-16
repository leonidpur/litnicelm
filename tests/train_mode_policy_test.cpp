// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// Checks TrainModePolicy::check, mode by mode: which checkpoint files must or
// must not exist, run ownership for the overwrite modes, checkpoint.source
// required or refused, the lineage check of resume, and the --resave path.
// Every refusal is a CheckpointError naming the mode; nothing falls back.
// The files are placeholders: the policy loads nothing.
// Usage: litnice_train_mode_policy_test <scratch dir>

#include "checkpoint_files.hpp"
#include "checkpoint_initializer.hpp"
#include "run_sidecar.hpp"
#include "train_mode_policy.hpp"
#include "composition/model_algo_config.hpp"
#include "composition/model_algo_factory.hpp"

#include <checkpoint.hpp>
#include <config.hpp>
#include <train_mode.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void check(bool ok, const std::string &what) {
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << "\n";
  if (!ok) {
    ++g_failures;
  }
}

std::string g_dir;

void write_file(const std::string &path, const std::string &text) {
  std::ofstream(path, std::ios::trunc) << text;
}

// A fresh directory per case, with the run's latest/best paths (not created)
// and a source checkpoint S (with .tokfp, owned by run "S") available to set
// as checkpoint.source.
struct Case {
  Config cfg{};
  std::string dir;
  std::string latest, best, source, resave;

  explicit Case(const std::string &name) : dir(g_dir + "/" + name) {
    fs::remove_all(dir);
    fs::create_directories(dir);
    latest = dir + "/R_latest.ckpt";
    best = dir + "/R_best.ckpt";
    source = dir + "/S.ckpt";
    resave = dir + "/resaved.ckpt";
    cfg.checkpoint.latest = latest;
    cfg.checkpoint.best = best;
    write_file(source, "source weights");
    write_file(source + ".tokfp", "fp");
    RunSidecar::write(source, RunSidecar::for_this_process("S"));
  }

  void use_source() { cfg.checkpoint.source = source; }

  // A checkpoint file of this run (or of owner), with its sidecar.
  void own(const std::string &path, const std::string &owner = "R") const {
    write_file(path, "weights");
    RunSidecar::write(path, RunSidecar::for_this_process(owner));
  }

  // latest started from source, as init_from records it.
  void latest_from_source(const std::string &recorded_path,
                          const std::string &recorded_sha) const {
    write_file(latest, "weights");
    RunRecord record = RunSidecar::for_this_process("R");
    record.lineage.push_back({recorded_path, recorded_sha, "S"});
    RunSidecar::write(latest, record);
  }
  std::string source_sha() const { return checkpoint_files::sha256(source); }

  // "" when check() passes, else the CheckpointError message.
  std::string run(TrainMode mode, const std::string &resave_path = "") const {
    const ModelAlgoFactory algo(ModelAlgoConfig{}, ModelRole::Training);
    const CheckpointInitializer initializer(cfg, algo);
    const TrainModePolicy policy(cfg, mode, "R", resave_path, initializer);
    try {
      policy.check();
    } catch (const CheckpointError &e) {
      return e.what();
    }
    return "";
  }
};

void expect_ok(const Case &c, TrainMode mode, const std::string &what,
               const std::string &resave_path = "") {
  const std::string error = c.run(mode, resave_path);
  check(error.empty(), train_mode::name(mode) + ": " + what +
                           (error.empty() ? "" : " (refused: " + error + ")"));
}

void expect_refused(const Case &c, TrainMode mode, const std::string &message,
                    const std::string &what, const std::string &resave_path = "") {
  const std::string error = c.run(mode, resave_path);
  const bool names_mode =
      mode == TrainMode::None || error.find("train " + train_mode::name(mode)) == 0 ||
      error.rfind("init_from ", 0) == 0;  // CheckpointInitializer's own refusals
  check(!error.empty() && names_mode && error.find(message) != std::string::npos,
        train_mode::name(mode) + ": " + what +
            (error.empty() ? " (passed)" : " -> " + error));
}

void test_none() {
  Case c("none");
  expect_refused(c, TrainMode::None, "train needs a mode: fresh_new|", "no mode is refused");
}

void test_fresh_new() {
  Case c("fresh_new");
  expect_ok(c, TrainMode::FreshNew, "no run files: starts");
  c.own(c.best);
  expect_refused(c, TrainMode::FreshNew, "checkpoint.best " + c.best + " exists",
                 "best alone exists: refused");
  fs::remove(c.best);
  c.own(c.latest);
  expect_refused(c, TrainMode::FreshNew,
                 "starts a new run, but checkpoint.latest " + c.latest +
                     " exists: use train resume to continue it, or train fresh_overwrite",
                 "latest exists (even this run's own): refused, names resume and overwrite");
  Case s("fresh_new_source");
  s.use_source();
  expect_refused(s, TrainMode::FreshNew, "starts from random weights, but checkpoint.source",
                 "checkpoint.source set: refused");
}

// fresh_overwrite and init_from_overwrite share the ownership rules.
void test_ownership(TrainMode mode) {
  const std::string tag = train_mode::name(mode);
  const bool source = train_mode::loads_source(mode);
  auto make = [&](const std::string &name) {
    Case c(tag + "_" + name);
    if (source) {
      c.use_source();
    }
    return c;
  };
  {
    Case c = make("empty");
    expect_ok(c, mode, "no run files: starts");
  }
  {
    Case c = make("own");
    c.own(c.latest);
    c.own(c.best);
    expect_ok(c, mode, "this run's latest and best: replaces them");
  }
  {
    Case c = make("legacy_own");
    write_file(c.latest, "weights");
    write_file(RunSidecar::path_for(c.latest), "20261201-101010-ab12_R\n");
    expect_ok(c, mode, "this run's latest, one-line sidecar: replaces it");
  }
  {
    Case c = make("other");
    c.own(c.latest, "Q");
    expect_refused(c, mode, "it belongs to run \"Q\", not this run \"R\"",
                   "another run's latest: refused");
  }
  {
    Case c = make("legacy_other");
    c.own(c.latest);
    write_file(c.best, "weights");
    write_file(RunSidecar::path_for(c.best), "20261201-101010-ab12_R_other\n");
    expect_refused(c, mode, "checkpoint.best " + c.best + ": it belongs to run \"R_other\"",
                   "another run's best, one-line sidecar: refused");
  }
  {
    Case c = make("no_sidecar");
    write_file(c.latest, "weights");
    expect_refused(c, mode, "its owner is unknown (no sidecar",
                   "latest without a sidecar: refused");
  }
  {
    Case c = make("unparsable");
    c.own(c.latest);
    write_file(c.best, "weights");
    write_file(RunSidecar::path_for(c.best), "garbage-without-run-name\n");
    expect_refused(c, mode, "refuses to replace checkpoint.best " + c.best +
                                ": its owner is unknown",
                   "best with an unparsable sidecar: refused");
  }
}

void test_fresh_overwrite() {
  test_ownership(TrainMode::FreshOverwrite);
  Case s("fresh_overwrite_source");
  s.use_source();
  expect_refused(s, TrainMode::FreshOverwrite, "starts from random weights",
                 "checkpoint.source set: refused");
}

// resume and resave_resume share the latest and lineage rules.
void test_resume_rules(TrainMode mode) {
  const std::string tag = train_mode::name(mode);
  const std::string resave = mode == TrainMode::ResaveResume ? "/resaved.ckpt" : "";
  auto resave_of = [&](const Case &c) { return resave.empty() ? "" : c.dir + resave; };
  {
    Case c(tag + "_missing");
    c.own(c.best);
    expect_refused(c, mode, "needs checkpoint.latest " + c.latest +
                                ", which does not exist; there is no fallback to a fresh start",
                   "no latest (best present): refused, no fallback", resave_of(c));
  }
  {
    Case c(tag + "_plain");
    c.own(c.latest);
    expect_ok(c, mode, "latest exists, no checkpoint.source: resumes", resave_of(c));
  }
  {
    Case c(tag + "_other_owner");
    c.own(c.latest, "Q");
    expect_ok(c, mode, "latest owned by another run: resumes (ownership is for overwrites)",
              resave_of(c));
  }
  {
    Case c(tag + "_match");
    c.use_source();
    c.latest_from_source(c.source, c.source_sha());
    expect_ok(c, mode, "checkpoint.source matches the lineage: resumes", resave_of(c));
  }
  {
    Case c(tag + "_no_lineage");
    c.use_source();
    c.own(c.latest);
    expect_refused(c, mode,
                   "records no lineage (started without init_from); remove checkpoint.source "
                   "from the config to resume a checkpoint without lineage",
                   "source set, latest without lineage: refused", resave_of(c));
  }
  {
    Case c(tag + "_no_sidecar");
    c.use_source();
    write_file(c.latest, "weights");
    expect_refused(c, mode, "records no lineage (no sidecar",
                   "source set, latest without a sidecar: refused", resave_of(c));
  }
  {
    Case c(tag + "_other_path");
    c.use_source();
    write_file(c.dir + "/S2.ckpt", "other source");
    c.latest_from_source(c.dir + "/S2.ckpt", c.source_sha());
    expect_refused(c, mode, "is not the source " + c.dir + "/S2.ckpt",
                   "source path differs from the lineage: refused", resave_of(c));
  }
  {
    Case c(tag + "_other_sha");
    c.use_source();
    c.latest_from_source(c.source, "0000");
    expect_refused(c, mode, "was started from sha256 0000",
                   "source sha256 differs from the lineage: refused", resave_of(c));
  }
  {
    Case c(tag + "_source_gone");
    c.use_source();
    c.latest_from_source(c.source, "0000");
    fs::remove(c.source);
    expect_refused(c, mode, "so it cannot be checked against the lineage",
                   "source recorded in the lineage is gone: refused", resave_of(c));
  }
}

void test_resume() { test_resume_rules(TrainMode::Resume); }

// init_from_new and init_from_overwrite share the source rules.
void test_source_rules(TrainMode mode, const std::string &resave = "") {
  const std::string tag = train_mode::name(mode);
  auto resave_of = [&](const Case &c) { return resave.empty() ? "" : c.dir + resave; };
  {
    Case c(tag + "_no_source");
    expect_refused(c, mode, "needs checkpoint.source", "no checkpoint.source: refused",
                   resave_of(c));
  }
  {
    Case c(tag + "_missing_source");
    c.cfg.checkpoint.source = c.dir + "/nothing.ckpt";
    expect_refused(c, mode, "nothing.ckpt: no such checkpoint", "missing source: refused",
                   resave_of(c));
  }
  {
    Case c(tag + "_no_tokfp");
    c.use_source();
    fs::remove(c.source + ".tokfp");
    expect_refused(c, mode, "no tokenizer fingerprint", "source without .tokfp: refused",
                   resave_of(c));
  }
  {
    Case c(tag + "_source_is_latest");
    c.own(c.latest);
    write_file(c.latest + ".tokfp", "fp");
    c.cfg.checkpoint.source = c.latest;
    expect_refused(c, mode, "is this run's own latest checkpoint",
                   "source is checkpoint.latest: refused", resave_of(c));
  }
  {
    Case c(tag + "_source_is_best");
    c.own(c.best);
    write_file(c.best + ".tokfp", "fp");
    c.cfg.checkpoint.source = c.dir + "/./R_best.ckpt";
    expect_refused(c, mode, "is this run's own best checkpoint",
                   "source is checkpoint.best (another spelling): refused", resave_of(c));
  }
}

void test_init_from_new() {
  test_source_rules(TrainMode::InitFromNew);
  {
    Case c("init_from_new_ok");
    c.use_source();
    expect_ok(c, TrainMode::InitFromNew, "source ready, no run files: starts");
  }
  {
    Case c("init_from_new_latest");
    c.use_source();
    c.own(c.latest);
    expect_refused(c, TrainMode::InitFromNew,
                   "exists: use train resume to continue it, or train init_from_overwrite",
                   "latest exists: refused, names init_from_overwrite");
  }
  {
    Case c("init_from_new_best");
    c.use_source();
    c.own(c.best);
    expect_refused(c, TrainMode::InitFromNew, "checkpoint.best " + c.best + " exists",
                   "best exists: refused");
  }
}

void test_init_from_overwrite() {
  test_source_rules(TrainMode::InitFromOverwrite);
  test_ownership(TrainMode::InitFromOverwrite);
}

// The --resave path must be new and none of the run's checkpoints.
void test_resave_path(TrainMode mode) {
  const std::string tag = train_mode::name(mode);
  auto prepare = [&](Case &c) {
    if (mode == TrainMode::ResaveResume) {
      c.own(c.latest);
    } else {
      c.use_source();
    }
  };
  {
    Case c(tag + "_resave_exists");
    prepare(c);
    write_file(c.resave, "old");
    expect_refused(c, mode, "--resave " + c.resave + " exists", "--resave path exists: refused",
                   c.resave);
  }
  {
    Case c(tag + "_resave_is_latest");
    prepare(c);
    c.own(c.latest);
    expect_refused(c, mode, "is checkpoint.latest", "--resave is checkpoint.latest: refused",
                   c.dir + "/./R_latest.ckpt");
  }
  {
    Case c(tag + "_resave_is_best");
    prepare(c);
    c.own(c.best);
    expect_refused(c, mode, "is checkpoint.best", "--resave is checkpoint.best: refused",
                   c.best);
  }
  if (mode == TrainMode::ResaveInitFrom) {
    Case c(tag + "_resave_is_source");
    prepare(c);
    expect_refused(c, mode, "is checkpoint.source", "--resave is checkpoint.source: refused",
                   c.source);
  }
}

void test_resave_resume() {
  test_resume_rules(TrainMode::ResaveResume);
  test_resave_path(TrainMode::ResaveResume);
}

void test_resave_init_from() {
  test_source_rules(TrainMode::ResaveInitFrom, "/resaved.ckpt");
  test_resave_path(TrainMode::ResaveInitFrom);
  {
    Case c("resave_init_from_ok");
    c.use_source();
    c.own(c.latest, "Q");
    c.own(c.best, "Q");
    expect_ok(c, TrainMode::ResaveInitFrom,
              "source ready, run files of any owner present: resaves (they are not written)",
              c.resave);
  }
}

void test_dry_run() {
  {
    Case c("dry_run_empty");
    expect_ok(c, TrainMode::DryRun, "no run files: runs");
  }
  {
    Case c("dry_run_files");
    c.own(c.latest, "Q");
    write_file(c.best, "weights");
    expect_ok(c, TrainMode::DryRun, "run files of any owner present: runs (writes nothing)");
  }
  {
    Case c("dry_run_source");
    c.use_source();
    expect_refused(c, TrainMode::DryRun, "starts from random weights",
                   "checkpoint.source set: refused");
  }
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <scratch dir>\n";
    return 2;
  }
  g_dir = argv[1];
  fs::remove_all(g_dir);
  fs::create_directories(g_dir);

  test_none();
  test_fresh_new();
  test_fresh_overwrite();
  test_resume();
  test_init_from_new();
  test_init_from_overwrite();
  test_resave_resume();
  test_resave_init_from();
  test_dry_run();

  std::cout << (g_failures == 0
                    ? "train_mode_policy: all passed\n"
                    : "train_mode_policy: " + std::to_string(g_failures) + " failed\n");
  return g_failures == 0 ? 0 : 1;
}
