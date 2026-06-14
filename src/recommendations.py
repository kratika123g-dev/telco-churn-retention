"""Customer retention recommendation engine."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RetentionRecommendation:
    priority: str
    category: str
    action: str
    rationale: str


def _risk_tier(probability: float) -> str:
    if probability >= 0.75:
        return "Critical"
    if probability >= 0.5:
        return "High"
    if probability >= 0.3:
        return "Medium"
    return "Low"


def generate_recommendations(
    customer: dict,
    churn_probability: float,
) -> list[RetentionRecommendation]:
    """Generate personalized retention recommendations based on customer profile."""
    recommendations: list[RetentionRecommendation] = []
    tier = _risk_tier(churn_probability)

    contract = customer.get("Contract", "")
    if contract == "Month-to-month":
        recommendations.append(
            RetentionRecommendation(
                priority="High",
                category="Contract",
                action="Offer a 12-month contract with a 15–20% loyalty discount.",
                rationale="Month-to-month customers have the highest churn rate in Telco data.",
            )
        )

    tenure = float(customer.get("tenure", 0))
    if tenure <= 12:
        recommendations.append(
            RetentionRecommendation(
                priority="High",
                category="Onboarding",
                action="Assign a dedicated onboarding specialist and schedule a 30-day check-in.",
                rationale="New customers within the first year are significantly more likely to churn.",
            )
        )

    monthly_charges = float(customer.get("MonthlyCharges", 0))
    if monthly_charges > 70:
        recommendations.append(
            RetentionRecommendation(
                priority="Medium",
                category="Pricing",
                action="Review plan fit and offer a bundled discount or downgrade option.",
                rationale="Higher monthly charges correlate with increased churn sensitivity.",
            )
        )

    internet_service = customer.get("InternetService", "")
    if internet_service in {"Fiber optic", "DSL"}:
        for service, label in [
            ("OnlineSecurity", "Online Security"),
            ("TechSupport", "Tech Support"),
            ("OnlineBackup", "Online Backup"),
        ]:
            if customer.get(service, "No") == "No":
                recommendations.append(
                    RetentionRecommendation(
                        priority="Medium",
                        category="Add-on Services",
                        action=f"Offer a 3-month free trial of {label}.",
                        rationale=f"Customers without {label} show higher churn among internet subscribers.",
                    )
                )

    payment_method = customer.get("PaymentMethod", "")
    if "Electronic check" in payment_method:
        recommendations.append(
            RetentionRecommendation(
                priority="Medium",
                category="Billing",
                action="Incentivize switch to automatic credit card or bank transfer ($5/month credit).",
                rationale="Electronic check payment method is associated with higher churn.",
            )
        )

    if customer.get("StreamingTV", "No") == "No" and customer.get("StreamingMovies", "No") == "No":
        if internet_service != "No":
            recommendations.append(
                RetentionRecommendation(
                    priority="Low",
                    category="Engagement",
                    action="Bundle streaming services at a promotional rate for 6 months.",
                    rationale="Streaming bundles increase product stickiness and reduce churn.",
                )
            )

    if customer.get("SeniorCitizen", 0) == 1 or customer.get("SeniorCitizen") == "Yes":
        recommendations.append(
            RetentionRecommendation(
                priority="Medium",
                category="Support",
                action="Provide priority phone support and simplified billing statements.",
                rationale="Senior customers benefit from proactive, accessible support channels.",
            )
        )

    if tier in {"Critical", "High"}:
        recommendations.insert(
            0,
            RetentionRecommendation(
                priority="Critical",
                category="Retention Outreach",
                action="Trigger immediate outreach: personal call from retention team within 24 hours.",
                rationale=f"Churn probability is {churn_probability:.1%} ({tier} risk).",
            ),
        )

    if not recommendations:
        recommendations.append(
            RetentionRecommendation(
                priority="Low",
                category="Loyalty",
                action="Send a thank-you note and loyalty rewards program invitation.",
                rationale="Customer shows low churn risk; reinforce positive relationship.",
            )
        )

    priority_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    recommendations.sort(key=lambda r: priority_order.get(r.priority, 99))
    return recommendations


def recommendations_to_dict(recommendations: list[RetentionRecommendation]) -> list[dict]:
    """Convert recommendations to serializable dicts."""
    return [
        {
            "priority": r.priority,
            "category": r.category,
            "action": r.action,
            "rationale": r.rationale,
        }
        for r in recommendations
    ]
