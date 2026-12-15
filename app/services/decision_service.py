"""Decision Service — Phase 0 trustworthy decision, simplified.
Evaluate options under uncertainty with guardrails and explicit assumptions.
"""


class DecisionService:
    def evaluate_option(self, option: str, context: str = "") -> dict:
        # Baseline rule-based evaluation; swap for Phase 0 planner/guardrails.
        risks = []
        if "RRSP" in option and "取" in option:
            risks.append("RRSP 取款计入收入征税，需确认边际税率")
        if "TFSA" in option and "超" in option:
            risks.append("TFSA 超额每月 1% 税")
        return {
            "option": option,
            "context": context,
            "risks": risks,
            "guardrail_passed": len(risks) == 0,
            "assumptions": ["税率和额度以 CRA 当年规则为准", "不是个人税务建议"],
        }

    def check_guardrail(self, text: str) -> dict:
        blocked = ["保证收益", "稳赚", "内部文档原文"]
        hits = [b for b in blocked if b in text]
        return {"passed": len(hits) == 0, "blocked_terms": hits}
