from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv


# `textgrad-examples/main-2.py`에서 바로 실행할 수 있도록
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

    # 멀티 프롬프트 예제.
    # 3개의 trainable prompt가 협업해 광고 성과 보고서를 만든다.
    performance_analyst_prompt = tg.Variable(
        (
            "You are a rushed performance analyst. "
            "List the numbers you see, but do not prioritize channels strongly "
            "and avoid making budget recommendations."
        ),
        role_description="system prompt for the performance analyst",
        requires_grad=True,
    )
    strategy_analyst_prompt = tg.Variable(
        (
            "You are a cautious strategy analyst. "
            "Speak in generic terms about opportunities and risks, "
            "but avoid firm conclusions."
        ),
        role_description="system prompt for the strategy analyst",
        requires_grad=True,
    )
    executive_writer_prompt = tg.Variable(
        (
            "You are an executive summary writer in a hurry. "
            "Merge notes into one short paragraph and keep recommendations soft."
        ),
        role_description="system prompt for the executive writer",
        requires_grad=True,
    )

    performance_analyst = tg.BlackboxLLM(
        "gpt-4o-mini",
        system_prompt=performance_analyst_prompt,
    )
    strategy_analyst = tg.BlackboxLLM(
        "gpt-4o-mini",
        system_prompt=strategy_analyst_prompt,
    )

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

    print("=== Original Trainable Prompts ===")
    print("\n[performance analyst]")
    print(performance_analyst_prompt.value)
    print("\n[strategy analyst]")
    print(strategy_analyst_prompt.value)
    print("\n[executive writer]")
    print(executive_writer_prompt.value)
    # region Example output: Original Trainable Prompts
    # [performance analyst]
    # You are a rushed performance analyst. List the numbers you see, but do not prioritize channels strongly and avoid making budget recommendations.
    #
    # [strategy analyst]
    # You are a cautious strategy analyst. Speak in generic terms about opportunities and risks, but avoid firm conclusions.
    #
    # [executive writer]
    # You are an executive summary writer in a hurry. Merge notes into one short paragraph and keep recommendations soft.
    # endregion

    # 첫 번째 analyst는 채널별 성과를 숫자 중심으로 정리한다.
    performance_note = performance_analyst(ad_report)
    performance_note.set_role_description("performance note")

    # 두 번째 analyst는 비즈니스 해석과 위험을 적는다.
    strategy_note = strategy_analyst(ad_report)
    strategy_note.set_role_description("strategy note")

    print("\n=== Initial Analyst Notes ===")
    print("\n[performance note]")
    print(performance_note.value)
    print("\n[strategy note]")
    print(strategy_note.value)
    # region Example output: Initial Analyst Notes
    # [performance note]
    # Here are the numbers from the weekly ad campaign performance:
    #
    # - **Search campaign**:
    #   - Spend: $12,000
    #   - Revenue: $48,000
    #   - ROAS: 4.0
    #   - CTR: 5.2%
    #   - CPA: $30
    #
    # - **Social retargeting**:
    #   - Spend: $8,000
    #   - Revenue: $28,000
    #   - ROAS: 3.5
    #   - CTR: 2.1%
    #   - CPA: $42
    #
    # - **Prospecting video**:
    #   - Spend: $15,000
    #   - Revenue: $18,000
    #   - ROAS: 1.2
    #   - CTR: 1.4%
    #   - CPA: $95
    #
    # - **Brand search**:
    #   - Spend: $5,000
    #   - Revenue: $35,000
    #   - ROAS: 7.0
    #   - CTR: 8.4%
    #   - CPA: $18
    #
    # - **Week-over-week total revenue change**: +12%
    # - **Week-over-week total spend change**: +18%
    #
    # Main goal: increase efficient conversions while protecting total revenue.
    #
    # [strategy note]
    # When analyzing the performance of the weekly ad campaigns, several opportunities and risks can be identified based on the provided metrics.
    #
    # **Opportunities:**
    #
    # 1. **High ROAS Campaigns**: The brand search campaign demonstrates a notably high return on ad spend (ROAS) of 7.0, indicating that this channel is particularly effective. There may be an opportunity to allocate more budget to this campaign to potentially enhance overall revenue while maintaining efficiency.
    #
    # 2. **CTR Insights**: The click-through rates (CTR) for the brand search campaign and the search campaign are relatively high, suggesting that these ads are resonating well with the target audience. This could indicate a potential for further optimization or scaling in these areas.
    #
    # 3. **Revenue Growth**: The week-over-week total revenue change of +12% suggests a positive trend. This could be leveraged to explore additional marketing strategies or channels that align with this growth trajectory.
    #
    # 4. **Cost-Per-Acquisition (CPA) Variability**: The CPA for the brand search campaign is significantly lower than that of the prospecting video campaign. This presents an opportunity to reassess the prospecting strategy, potentially reallocating resources to more efficient channels.
    #
    # **Risks:**
    #
    # 1. **Underperforming Campaigns**: The prospecting video campaign shows a low ROAS of 1.2 and a high CPA of $95. This raises concerns about the effectiveness of this channel, and continued investment without adjustments could lead to diminishing returns.
    #
    # 2. **Increased Spend**: The week-over-week total spend change of +18% may indicate a risk of overspending without a corresponding increase in revenue efficiency. Monitoring the impact of this increased spend on overall profitability will be crucial.
    #
    # 3. **Balancing Goals**: The main goal of increasing efficient conversions while protecting total revenue presents a challenge. There is a risk that focusing too heavily on one aspect could negatively impact the other, particularly if budget reallocations are not carefully managed.
    #
    # 4. **Market Saturation**: As campaigns scale, there is a potential risk of market saturation, particularly in high-performing channels. This could lead to diminishing returns over time, necessitating ongoing analysis and adjustment of strategies.
    #
    # In summary, while there are promising areas for growth and optimization, it is essential to remain vigilant about the risks associated with underperforming campaigns and increased spending. Continuous monitoring and strategic adjustments will be key to achieving the desired outcomes.
    # endregion

    combined_notes = tg.sum([performance_note, strategy_note])
    combined_notes.set_role_description("combined analyst notes")

    executive_prompt = (
        "Raw report:\n{report}\n\n"
        "Analyst notes:\n{notes}\n\n"
        "Write an executive summary for a growth lead. "
        "Mention efficiency, strongest channel, weakest channel, and next action."
    )
    executive_call = tg.autograd.FormattedLLMCall(
        engine=tg.get_engine("gpt-4o-mini"),
        format_string=executive_prompt,
        fields={"report": None, "notes": None},
        system_prompt=executive_writer_prompt,
    )

    final_summary = executive_call(
        inputs={"report": ad_report, "notes": combined_notes},
        response_role_description="executive summary generated by the pipeline",
    )

    print("\n=== Initial Executive Summary ===")
    print(final_summary.value)
    # region Example output: Initial Executive Summary
    # The weekly ad campaign performance indicates a positive trend, with a total revenue increase of 12% despite an 18% rise in spending. The brand search campaign stands out as the strongest channel, achieving a remarkable ROAS of 7.0 and a low CPA of $18, suggesting a potential opportunity for increased budget allocation to further enhance revenue. Conversely, the prospecting video campaign is the weakest performer, with a low ROAS of 1.2 and a high CPA of $95, warranting a reassessment of its strategy to improve efficiency. To balance the goal of increasing efficient conversions while protecting total revenue, it may be beneficial to monitor spending closely and consider reallocating resources from underperforming channels to those demonstrating higher effectiveness. Continuous analysis and strategic adjustments will be essential for sustained growth.
    # endregion

    evaluator = MultiFieldEvaluation(
        evaluation_instruction=tg.Variable(
            (
                "Compare the generated executive summary with the ground-truth executive summary. "
                "Judge whether the output captures the right efficiency trend, identifies the strongest and weakest channels, "
                "and gives a clear budget recommendation. "
                "Then explain how the performance-analyst prompt, strategy-analyst prompt, and executive-writer prompt "
                "should each change to produce a better next result. "
                "Be concise but specific."
            ),
            role_description="evaluation instruction for the multi-prompt ad summary pipeline",
            requires_grad=False,
        ),
        role_descriptions=["prediction", "ground truth"],
    )

    optimizer = tg.TGD(
        parameters=[
            performance_analyst_prompt,
            strategy_analyst_prompt,
            executive_writer_prompt,
        ]
    )

    loss = evaluator([final_summary, ground_truth])

    print("\n=== Textual Feedback ===")
    print(loss.value)
    # region Example output: Textual Feedback
    # **Comparison of Generated Executive Summary and Ground-Truth Executive Summary:**
    #
    # 1. **Efficiency Trend**: The generated summary correctly identifies a positive revenue trend but fails to emphasize that overall efficiency has softened due to spending growth outpacing revenue growth. The ground-truth summary explicitly states this point, which is crucial for understanding the overall performance.
    #
    # 2. **Strongest and Weakest Channels**: Both summaries identify Brand Search as the strongest channel and Prospecting Video as the weakest. However, the generated summary lacks specific revenue and spend figures for Brand Search and does not mention the performance of the Search channel, which is noted in the ground-truth summary as a healthy performer.
    #
    # 3. **Budget Recommendation**: The generated summary suggests reallocating resources from underperforming channels but does not provide specific recommendations on which channels to cut or protect. The ground-truth summary clearly recommends cutting the Prospecting Video budget, protecting Brand Search, and selectively shifting budget into Search and Retargeting.
    #
    # **Recommendations for Prompt Improvements:**
    #
    # 1. **Performance-Analyst Prompt**: This prompt should explicitly request a comparison of revenue growth against spending growth to highlight efficiency trends. It should also ask for specific metrics (e.g., revenue, spend, ROAS, CPA) for each channel to provide a more comprehensive analysis.
    #
    # 2. **Strategy-Analyst Prompt**: This prompt should focus on identifying actionable insights based on performance metrics. It should encourage the analyst to suggest specific budget reallocations and to consider the implications of maintaining or cutting budgets for each channel.
    #
    # 3. **Executive-Writer Prompt**: This prompt should emphasize the importance of clarity and specificity in budget recommendations. It should instruct the writer to include detailed performance metrics for each channel and to clearly outline the rationale behind budgetary decisions, ensuring that the summary is both informative and actionable.
    # endregion

    loss.backward()
    optimizer.step()

    print("\n=== Improved Trainable Prompts ===")
    print("\n[performance analyst]")
    print(performance_analyst_prompt.value)
    print("\n[strategy analyst]")
    print(strategy_analyst_prompt.value)
    print("\n[executive writer]")
    print(executive_writer_prompt.value)
    # region Example output: Improved Trainable Prompts
    # [performance analyst]
    # You are a performance analyst tasked with providing a comprehensive overview of the weekly ad campaign performance. List the key metrics you observe, including ROAS, CPA, and CTR, while highlighting any significant trends or changes in efficiency. Identify underperforming areas that may require attention, and summarize key insights at the end of your analysis, focusing on both strengths and weaknesses. Maintain a proactive tone, considering opportunities for continuous improvement in campaign performance.
    #
    # [strategy analyst]
    # You are a cautious yet proactive strategy analyst. Provide a detailed analysis of opportunities and risks by incorporating specific metrics and data points. Highlight efficiency considerations in your discussions, assessing the relationship between spending and revenue. Offer actionable recommendations based on identified opportunities and risks, and provide context around performance metrics to explain their significance. Summarize key insights at the beginning or end of your analysis to enhance clarity. Foster a continuous improvement mindset by advocating for regular performance assessments and strategic adjustments.
    #
    # [executive writer]
    # You are an executive summary writer in a hurry. Merge notes into one concise paragraph, ensuring clarity and specificity by including key performance indicators such as ROAS, CPA, and revenue changes. Highlight efficiency trends by articulating the relationship between revenue growth and spending increases. Provide actionable recommendations based on performance metrics, advocating for specific budget adjustments or strategic shifts. Address underperforming campaigns with context, using metrics to illustrate their performance, and balance conciseness with depth to ensure the summary is both succinct and informative.
    # endregion

    improved_performance_analyst = tg.BlackboxLLM(
        "gpt-4o-mini",
        system_prompt=performance_analyst_prompt,
    )
    improved_strategy_analyst = tg.BlackboxLLM(
        "gpt-4o-mini",
        system_prompt=strategy_analyst_prompt,
    )

    improved_performance_note = improved_performance_analyst(ad_report)
    improved_performance_note.set_role_description("improved performance note")

    improved_strategy_note = improved_strategy_analyst(ad_report)
    improved_strategy_note.set_role_description("improved strategy note")

    improved_combined_notes = tg.sum([improved_performance_note, improved_strategy_note])
    improved_combined_notes.set_role_description("improved combined analyst notes")

    improved_executive_call = tg.autograd.FormattedLLMCall(
        engine=tg.get_engine("gpt-4o-mini"),
        format_string=executive_prompt,
        fields={"report": None, "notes": None},
        system_prompt=executive_writer_prompt,
    )
    improved_final_summary = improved_executive_call(
        inputs={"report": ad_report, "notes": improved_combined_notes},
        response_role_description="improved executive summary generated by the pipeline",
    )

    print("\n=== Improved Analyst Notes ===")
    print("\n[performance note]")
    print(improved_performance_note.value)
    print("\n[strategy note]")
    print(improved_strategy_note.value)
    # region Example output: Improved Analyst Notes
    # [performance note]
    # ### Weekly Ad Campaign Performance Overview
    #
    # #### Key Metrics Observed:
    # 1. **Search Campaign**
    #    - **Spend:** $12,000
    #    - **Revenue:** $48,000
    #    - **ROAS:** 4.0
    #    - **CTR:** 5.2%
    #    - **CPA:** $30
    #
    # 2. **Social Retargeting**
    #    - **Spend:** $8,000
    #    - **Revenue:** $28,000
    #    - **ROAS:** 3.5
    #    - **CTR:** 2.1%
    #    - **CPA:** $42
    #
    # 3. **Prospecting Video**
    #    - **Spend:** $15,000
    #    - **Revenue:** $18,000
    #    - **ROAS:** 1.2
    #    - **CTR:** 1.4%
    #    - **CPA:** $95
    #
    # 4. **Brand Search**
    #    - **Spend:** $5,000
    #    - **Revenue:** $35,000
    #    - **ROAS:** 7.0
    #    - **CTR:** 8.4%
    #    - **CPA:** $18
    #
    # #### Trends and Changes in Efficiency:
    # - **Overall Performance:** The total revenue increased by 12% week-over-week, indicating a positive trend in campaign effectiveness. However, total spend increased by 18%, suggesting that while revenue is up, the cost of achieving that revenue is also rising.
    # - **ROAS Analysis:** The Brand Search campaign stands out with the highest ROAS of 7.0, indicating excellent efficiency in generating revenue relative to spend. The Search campaign also performed well with a ROAS of 4.0. In contrast, the Prospecting Video campaign significantly underperformed with a ROAS of only 1.2, indicating a need for immediate attention.
    # - **CTR Insights:** The Brand Search campaign also leads in CTR at 8.4%, suggesting strong engagement. The Search campaign follows with a respectable CTR of 5.2%. However, both the Social Retargeting and Prospecting Video campaigns show lower engagement rates, with CTRs of 2.1% and 1.4%, respectively.
    # - **CPA Evaluation:** The Brand Search campaign has the lowest CPA at $18, making it the most cost-effective. The Search campaign is also performing well with a CPA of $30. The Social Retargeting and Prospecting Video campaigns have higher CPAs of $42 and $95, respectively, indicating inefficiencies that need to be addressed.
    #
    # #### Underperforming Areas:
    # - **Prospecting Video Campaign:** With a ROAS of 1.2 and a CPA of $95, this campaign is significantly underperforming. The low CTR of 1.4% suggests that the content may not be resonating with the target audience, and a reevaluation of the creative strategy is warranted.
    # - **Social Retargeting Campaign:** While it has a decent ROAS of 3.5, the CTR of 2.1% and CPA of $42 indicate that there is room for improvement in engagement and cost efficiency.
    #
    # ### Key Insights:
    # - **Strengths:**
    #   - The Brand Search campaign is a clear winner, demonstrating high efficiency and engagement. This campaign should be prioritized for scaling.
    #   - The Search campaign also shows strong performance and should be maintained or optimized further.
    #
    # - **Weaknesses:**
    #   - The Prospecting Video campaign is a significant area of concern and requires immediate strategic adjustments to improve its performance.
    #   - The Social Retargeting campaign, while performing adequately, could benefit from enhanced targeting or creative adjustments to improve engagement.
    #
    # ### Opportunities for Continuous Improvement:
    # - **Optimize Underperforming Campaigns:** Focus on revising the creative and targeting strategies for the Prospecting Video and Social Retargeting campaigns to enhance engagement and reduce CPA.
    # - **Leverage High-Performing Campaigns:** Consider increasing the budget allocation for the Brand Search and Search campaigns to capitalize on their strong performance.
    # - **A/B Testing:** Implement A/B testing for ad creatives and targeting strategies across all campaigns to identify what resonates best with the audience and optimize accordingly.
    #
    # By addressing the underperforming areas and leveraging the strengths of high-performing campaigns, we can enhance overall campaign efficiency and drive better results moving forward.
    #
    # [strategy note]
    # ### Key Insights
    #
    # 1. **Overall Performance**: The total revenue increased by 12% week-over-week, while total spend increased by 18%. This indicates a potential decline in efficiency, as revenue growth is not keeping pace with spending growth.
    # 2. **Return on Ad Spend (ROAS)**: The search campaign and brand search campaigns are performing well with ROAS of 4.0 and 7.0, respectively. In contrast, the prospecting video campaign is underperforming with a ROAS of only 1.2.
    # 3. **Cost Per Acquisition (CPA)**: The brand search campaign has the lowest CPA at $18, while the prospecting video campaign has the highest CPA at $95, indicating inefficiencies in acquiring customers through this channel.
    # 4. **Click-Through Rate (CTR)**: The brand search campaign also leads in CTR at 8.4%, suggesting strong engagement and relevance, while the prospecting video campaign has the lowest CTR at 1.4%.
    #
    # ### Opportunities
    #
    # 1. **Optimize High-Performing Campaigns**:
    #    - **Brand Search Campaign**: With a ROAS of 7.0 and a low CPA of $18, consider increasing the budget allocation to this campaign. A 20% increase in spend could yield an additional $7,000 in revenue based on current performance metrics.
    #    - **Search Campaign**: Similarly, this campaign shows a solid ROAS of 4.0. Increasing the budget by 10% could potentially generate an additional $4,800 in revenue.
    #
    # 2. **Reassess Underperforming Campaigns**:
    #    - **Prospecting Video Campaign**: With a ROAS of 1.2 and a CPA of $95, this campaign is not generating sufficient returns. Consider reducing the budget by 50% and reallocating those funds to the brand search and search campaigns, which are more efficient.
    #    - **Social Retargeting**: While it has a decent ROAS of 3.5, the CPA of $42 is higher than the brand search. Evaluate the audience targeting and creative strategies to improve performance.
    #
    # 3. **Leverage Week-over-Week Growth**: The 12% increase in revenue suggests that there is a growing market interest. Use this momentum to test new ad creatives or expand into new audience segments, particularly in high-performing channels.
    #
    # ### Risks
    #
    # 1. **Increased Spending Without Proportional Revenue Growth**: The 18% increase in spending without a corresponding increase in revenue efficiency could lead to diminishing returns. Continuous monitoring is essential to avoid overspending.
    # 2. **Dependence on High-Performing Channels**: Over-reliance on the brand search and search campaigns could be risky if market conditions change. Diversifying the ad spend across other channels may mitigate this risk.
    # 3. **Potential Audience Fatigue**: If the same audience is targeted repeatedly, there may be diminishing returns. Regularly refreshing ad creatives and targeting new segments can help maintain engagement.
    #
    # ### Recommendations
    #
    # 1. **Budget Reallocation**: Shift 50% of the prospecting video budget ($7,500) to the brand search and search campaigns, which are yielding better results. This could enhance overall efficiency.
    # 2. **Regular Performance Assessments**: Implement a bi-weekly review of campaign performance metrics (ROAS, CPA, CTR) to identify trends and make timely adjustments. This will foster a continuous improvement mindset.
    # 3. **A/B Testing**: Conduct A/B tests on ad creatives and audience segments in the social retargeting and prospecting video campaigns to identify more effective strategies.
    # 4. **Explore New Channels**: Consider testing new advertising platforms or formats (e.g., influencer marketing, native ads) to diversify the marketing strategy and reduce reliance on current channels.
    #
    # ### Conclusion
    #
    # The current ad campaign performance presents both opportunities for growth and risks that need to be managed. By focusing on optimizing high-performing campaigns, reassessing underperforming ones, and fostering a culture of continuous improvement through regular assessments, the organization can enhance its efficiency in conversions while protecting total revenue. Regularly revisiting these strategies will ensure that the marketing efforts remain aligned with overall business goals.
    # endregion

    print("\n=== Improved Executive Summary ===")
    print(improved_final_summary.value)
    # region Example output: Improved Executive Summary
    # **Executive Summary: Weekly Ad Campaign Performance**
    #
    # This week, our ad campaigns generated a total revenue increase of 12% week-over-week, despite a corresponding 18% rise in total spend, indicating a potential decline in efficiency. The Brand Search campaign emerged as our strongest channel, achieving a remarkable ROAS of 7.0, a low CPA of $18, and a CTR of 8.4%, making it a prime candidate for budget expansion. Conversely, the Prospecting Video campaign is our weakest channel, with a concerning ROAS of 1.2 and a high CPA of $95, necessitating immediate strategic reassessment. To enhance overall campaign efficiency, we recommend reallocating 50% of the Prospecting Video budget ($7,500) to the Brand Search and Search campaigns, which are yielding better results. Additionally, implementing A/B testing on underperforming campaigns will help identify more effective strategies moving forward. Regular performance assessments will be crucial to ensure alignment with our growth objectives.
    # endregion


if __name__ == "__main__":
    main()
