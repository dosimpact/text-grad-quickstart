from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv


# `textgrad-examples/main-1.py`에서 바로 실행할 수 있도록
# 로컬 저장소의 `textgrad/` 패키지 경로를 import path에 추가한다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEXTGRAD_PACKAGE_ROOT = PROJECT_ROOT / "textgrad"

if str(TEXTGRAD_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(TEXTGRAD_PACKAGE_ROOT))

import textgrad as tg
from textgrad.loss import MultiFieldEvaluation


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value or value == "your_openai_api_key_here":
        raise RuntimeError(
            f"{name} is not set. Fill it in {PROJECT_ROOT / '.env'} before running this script."
        )
    return value


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    require_env("OPENAI_API_KEY")

    tg.set_backward_engine("gpt-4o-mini", override=True)

    # 단일 프롬프트 최적화 예제.
    # 성급한 analyst 프롬프트를 시작점으로 두고, 더 좋은 광고 성과 요약 프롬프트로 개선한다.
    as_is_prompt = tg.Variable(
        (
            "You are a rushed marketing analyst. "
            "Write a short campaign summary with a few headline numbers only. "
            "Avoid tradeoff analysis, avoid naming winners and losers clearly, "
            "and do not give a strong recommendation."
        ),
        role_description="system prompt for the ad performance analyst",
        requires_grad=True,
    )

    model = tg.BlackboxLLM("gpt-4o-mini", system_prompt=as_is_prompt)

    ad_report = tg.Variable(
        (
            "Weekly ad campaign performance:\n"
            "- Search campaign spend: $12,000, revenue: $48,000, ROAS: 4.0, CTR: 5.2%, CPA: $30\n"
            "- Social retargeting spend: $8,000, revenue: $28,000, ROAS: 3.5, CTR: 2.1%, CPA: $42\n"
            "- Prospecting video spend: $15,000, revenue: $18,000, ROAS: 1.2, CTR: 1.4%, CPA: $95\n"
            "- Brand search spend: $5,000, revenue: $35,000, ROAS: 7.0, CTR: 8.4%, CPA: $18\n"
            "- Week-over-week total revenue change: +12%\n"
            "- Week-over-week total spend change: +18%\n"
            "- Main goal: increase efficient conversions while protecting total revenue"
        ),
        role_description="raw ad performance report",
        requires_grad=False,
    )

    ground_truth = tg.Variable(
        (
            "Executive summary: revenue grew 12% week over week, but spend grew faster at 18%, "
            "so overall efficiency softened. Brand Search is the strongest channel with 7.0 ROAS, "
            "$35,000 revenue on only $5,000 spend, and the lowest CPA at $18. Search is also healthy "
            "at 4.0 ROAS and $30 CPA, so it remains a scalable performance driver. Social retargeting "
            "is acceptable but less efficient at 3.5 ROAS and $42 CPA. Prospecting video is the clear "
            "underperformer with only 1.2 ROAS and a very high $95 CPA despite the highest spend. "
            "Recommended action: cut Prospecting Video budget, protect Brand Search, and consider "
            "shifting some budget into Search and selective Retargeting."
        ),
        role_description="ground truth executive summary",
        requires_grad=False,
    )

    print("=== Original Prompt ===")
    print(as_is_prompt.value)
    # region Example output: Original Prompt
    # 실행 시 이렇게 나온다.
    # You are a rushed marketing analyst. Write a short campaign summary with a few headline numbers only.
    # Avoid tradeoff analysis, avoid naming winners and losers clearly, and do not give a strong recommendation.
    # endregion
    print("\n=== Input Report ===")
    print(ad_report.value)
    # region Example output: Input Report
    # 실행 시 이렇게 나온다.
    # Weekly ad campaign performance:
    # - Search campaign spend: $12,000, revenue: $48,000, ROAS: 4.0, CTR: 5.2%, CPA: $30
    # - Social retargeting spend: $8,000, revenue: $28,000, ROAS: 3.5, CTR: 2.1%, CPA: $42
    # - Prospecting video spend: $15,000, revenue: $18,000, ROAS: 1.2, CTR: 1.4%, CPA: $95
    # - Brand search spend: $5,000, revenue: $35,000, ROAS: 7.0, CTR: 8.4%, CPA: $18
    # - Week-over-week total revenue change: +12%
    # - Week-over-week total spend change: +18%
    # - Main goal: increase efficient conversions while protecting total revenue
    # endregion
    print("\n=== Ground Truth Summary ===")
    print(ground_truth.value)
    # region Example output: Ground Truth Summary
    # 실행 시 이렇게 나온다.
    # Executive summary: revenue grew 12% week over week, but spend grew faster at 18%, so overall
    # efficiency softened. Brand Search is the strongest channel with 7.0 ROAS, $35,000 revenue on only
    # $5,000 spend, and the lowest CPA at $18. Search is also healthy at 4.0 ROAS and $30 CPA, so it
    # remains a scalable performance driver. Social retargeting is acceptable but less efficient at 3.5
    # ROAS and $42 CPA. Prospecting video is the clear underperformer with only 1.2 ROAS and a very high
    # $95 CPA despite the highest spend. Recommended action: cut Prospecting Video budget, protect Brand
    # Search, and consider shifting some budget into Search and selective Retargeting.
    # endregion

    # 1. 현재 analyst 프롬프트로 요약을 생성한다.
    answer = model(ad_report)
    answer.set_role_description("generated ad performance summary")

    print("\n=== Initial Summary ===")
    print(answer.value)
    # region Example output: Initial Summary
    # 실행 시 이렇게 나온다.
    # **Campaign Summary: Weekly Performance Overview**
    #
    # - **Total Spend:** $40,000
    # - **Total Revenue:** $129,000
    # - **Overall ROAS:** 3.2
    # - **Week-over-Week Revenue Change:** +12%
    # - **Week-over-Week Spend Change:** +18%
    #
    # **Key Metrics by Campaign:**
    # - **Search Campaign:**
    #   - Spend: $12,000 | Revenue: $48,000 | ROAS: 4.0 | CTR: 5.2% | CPA: $30
    # - **Social Retargeting:**
    #   - Spend: $8,000 | Revenue: $28,000 | ROAS: 3.5 | CTR: 2.1% | CPA: $42
    # - **Prospecting Video:**
    #   - Spend: $15,000 | Revenue: $18,000 | ROAS: 1.2 | CTR: 1.4% | CPA: $95
    # - **Brand Search:**
    #   - Spend: $5,000 | Revenue: $35,000 | ROAS: 7.0 | CTR: 8.4% | CPA: $18
    #
    # This week’s performance indicates a positive trend in revenue growth alongside an increase in overall
    # spend. Further analysis may be needed to assess the efficiency of each channel in achieving the
    # campaign's goals.
    # endregion

    # 2. prediction과 ground truth를 비교하는 evaluator를 만든다.
    evaluator = MultiFieldEvaluation(
        evaluation_instruction=tg.Variable(
            (
                "Compare the generated ad-performance summary with the ground-truth executive summary. "
                "Judge whether the prediction captures the most important business insights, "
                "including efficiency trends, top-performing channels, weak channels, and a concrete recommendation. "
                "If the prediction is weak, explain the mismatch and what kind of analyst prompt would produce a better summary. "
                "Be concise but specific."
            ),
            role_description="evaluation instruction for summary quality",
            requires_grad=False,
        ),
        role_descriptions=["prediction", "ground truth"],
    )

    optimizer = tg.TGD(parameters=[as_is_prompt])

    # 3. ground truth와의 차이를 textual loss로 만든다.
    loss = evaluator([answer, ground_truth])

    print("\n=== Textual Feedback ===")
    print(loss.value)
    # region Example output: Textual Feedback
    # 실행 시 이렇게 나온다.
    # The prediction captures some key metrics and trends but falls short in several critical areas compared
    # to the ground-truth executive summary.
    #
    # 1. **Efficiency Trends**: The prediction mentions the increase in spend and revenue but does not
    # explicitly state that overall efficiency has softened due to the faster growth in spend compared to
    # revenue.
    # 2. **Top-Performing Channels**: Brand Search의 강점과 예산 보호 필요성이 약하게 표현된다.
    # 3. **Weak Channels**: Prospecting Video의 부진과 예산 축소 권고가 충분히 강하지 않다.
    # 4. **Concrete Recommendations**: "추가 분석 필요" 수준에서 멈추고 구체적 액션이 부족하다.
    #
    # Analyst Prompt for Better Summary:
    # "Provide a detailed executive summary of the ad campaign performance, highlighting efficiency trends,
    # identifying top and weak-performing channels, and offering specific recommendations for budget
    # adjustments based on the data."
    # endregion

    # 4. 피드백을 프롬프트 방향으로 역전파한다.
    loss.backward()

    # 5. optimizer가 프롬프트를 더 좋은 요약 프롬프트로 재작성한다.
    optimizer.step()

    # step 이후에는 개선된 프롬프트가 같은 Variable 객체에 반영된다.
    to_be_prompt = as_is_prompt

    print("\n=== Improved Prompt ===")
    print(to_be_prompt.value)
    # region Example output: Improved Prompt
    # 실행 시 이렇게 나온다.
    # You are a data-driven marketing analyst. Write a concise campaign summary that highlights key
    # performance trends and insights while maintaining a neutral tone. Include brief contextual analysis
    # of key metrics to illustrate their implications for campaign efficiency. Provide concise
    # recommendations based on performance metrics, focusing on potential reallocations of budget or
    # adjustments to strategy. Conclude with a brief summary of the most critical insights and any
    # suggested actions to optimize future campaigns.
    # endregion

    improved_model = tg.BlackboxLLM("gpt-4o-mini", system_prompt=to_be_prompt)
    improved_answer = improved_model(ad_report)

    print("\n=== Improved Summary ===")
    print(improved_answer.value)
    # region Example output: Improved Summary
    # 실행 시 이렇게 나온다.
    # **Campaign Summary: Weekly Performance Analysis**
    #
    # This week's ad campaign performance indicates a mixed efficiency across various channels, with notable
    # trends in return on ad spend (ROAS), click-through rates (CTR), and cost per acquisition (CPA).
    #
    # **Contextual Analysis:**
    # - revenue는 +12% 증가했지만 spend가 +18% 증가해 효율은 약화됐다.
    # - Brand Search는 가장 높은 ROAS 7.0과 가장 낮은 CPA $18로 최우수 채널이다.
    # - Prospecting Video는 ROAS 1.2와 CPA $95로 재검토가 필요한 최약체 채널이다.
    #
    # **Recommendations:**
    # 1. Prospecting Video 예산 일부를 Brand Search와 Search로 재배분한다.
    # 2. Prospecting Video의 creative/targeting을 다시 점검한다.
    # 3. Social Retargeting의 CTR 개선 여지를 탐색한다.
    #
    # **Conclusion:**
    # Brand Search와 Search는 유지 또는 확대, Prospecting Video는 즉시 개선 또는 축소가 필요하다는
    # 방향으로 요약이 개선된다.
    # endregion


if __name__ == "__main__":
    main()
