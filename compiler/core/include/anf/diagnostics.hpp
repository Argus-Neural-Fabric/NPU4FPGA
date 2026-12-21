#ifndef ANF_DIAGNOSTICS_HPP
#define ANF_DIAGNOSTICS_HPP

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace anf {

enum class Severity { Info, Warning, Error };

struct IssueDetail {
    int node_index = -1;
    std::string node_name;
    std::string op_type;
    std::string output;
    std::string severity = "error";
    std::string reason_key;
    std::string hint_key;
    std::string detail;
};

struct Diagnostic {
    Severity severity = Severity::Error;
    std::string code;
    std::string message;  // Technical fallback (English)
    std::vector<std::pair<std::string, std::string>> params;
    std::vector<IssueDetail> issues;

    static Diagnostic make(Severity sev, std::string code, std::string msg,
                           std::vector<std::pair<std::string, std::string>> params = {},
                           std::vector<IssueDetail> issues = {}) {
        return Diagnostic{sev, std::move(code), std::move(msg), std::move(params), std::move(issues)};
    }
};

class CompilerError : public std::runtime_error {
public:
    explicit CompilerError(Diagnostic diag)
        : std::runtime_error(diag.message), diag_(std::move(diag)) {}

    CompilerError(const std::string& code, const std::string& msg,
                  std::vector<std::pair<std::string, std::string>> params = {},
                  std::vector<IssueDetail> issues = {})
        : std::runtime_error(msg),
          diag_(Diagnostic::make(Severity::Error, code, msg, std::move(params), std::move(issues))) {}

    const Diagnostic& diagnostic() const noexcept { return diag_; }

private:
    Diagnostic diag_;
};

}  // namespace anf

#endif  // ANF_DIAGNOSTICS_HPP
