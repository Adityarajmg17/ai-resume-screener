"""
Skill Gap Analyzer Module
==========================
Identifies and classifies skill gaps for each candidate,
providing actionable recommendations.
"""


class SkillGapAnalyzer:
    """Analyzes skill gaps between candidates and job requirements."""

    # Approximate learning suggestions for common skill categories
    LEARNING_RESOURCES = {
        "programming_languages": "Online courses (Codecademy, freeCodeCamp), practice on LeetCode/HackerRank",
        "web_frameworks": "Official documentation tutorials, build personal projects",
        "databases": "Database courses on Coursera/Udemy, hands-on practice with sample datasets",
        "cloud_devops": "Cloud provider free tiers (AWS Free Tier, GCP Free), certification courses",
        "data_science_ml": "Kaggle competitions, Andrew Ng's courses, fast.ai",
        "tools_platforms": "Practice in daily workflow, YouTube tutorials",
        "methodologies": "Books (Clean Code, Design Patterns), team practice",
        "soft_skills": "Workshops, team activities, Toastmasters (for communication)",
    }

    def __init__(self, skill_extractor):
        """
        Args:
            skill_extractor: An initialized SkillExtractor instance
                            (used to map skills to categories)
        """
        self.skill_extractor = skill_extractor

    def analyze_gaps(self, skill_match: dict) -> dict:
        """
        Analyze skill gaps for a single candidate.

        Args:
            skill_match: output from SkillExtractor.match_skills()

        Returns:
            dict with:
                - critical_gaps: list of dicts (skill, category, priority, suggestion)
                - nice_to_have_gaps: list of dicts (skill, category, priority, suggestion)
                - gap_summary: dict with counts and severity
                - strengths: list of matched skills with categories
        """
        critical_gaps = []
        for skill in skill_match.get("missing_required", []):
            category = self.skill_extractor.skill_to_category.get(
                skill.lower(), "other"
            )
            critical_gaps.append({
                "skill": skill,
                "category": category,
                "priority": "HIGH",
                "suggestion": self.LEARNING_RESOURCES.get(
                    category, "Self-study and practice"
                ),
            })

        nice_to_have_gaps = []
        for skill in skill_match.get("missing_preferred", []):
            category = self.skill_extractor.skill_to_category.get(
                skill.lower(), "other"
            )
            nice_to_have_gaps.append({
                "skill": skill,
                "category": category,
                "priority": "LOW",
                "suggestion": self.LEARNING_RESOURCES.get(
                    category, "Self-study and practice"
                ),
            })

        # Build strengths list
        strengths = []
        for skill in (
            skill_match.get("matched_required", [])
            + skill_match.get("matched_preferred", [])
        ):
            category = self.skill_extractor.skill_to_category.get(
                skill.lower(), "other"
            )
            strengths.append({"skill": skill, "category": category})

        # Severity assessment
        total_required = len(skill_match.get("missing_required", [])) + len(
            skill_match.get("matched_required", [])
        )
        missing_count = len(skill_match.get("missing_required", []))

        if total_required == 0:
            severity = "NONE"
        elif missing_count == 0:
            severity = "NONE"
        elif missing_count / total_required <= 0.25:
            severity = "LOW"
        elif missing_count / total_required <= 0.5:
            severity = "MODERATE"
        elif missing_count / total_required <= 0.75:
            severity = "HIGH"
        else:
            severity = "CRITICAL"

        gap_summary = {
            "total_required_skills": total_required,
            "matched_required": len(skill_match.get("matched_required", [])),
            "missing_required": missing_count,
            "missing_preferred": len(skill_match.get("missing_preferred", [])),
            "severity": severity,
            "fit_percentage": round(
                skill_match.get("required_match_ratio", 0) * 100, 1
            ),
        }

        return {
            "critical_gaps": critical_gaps,
            "nice_to_have_gaps": nice_to_have_gaps,
            "gap_summary": gap_summary,
            "strengths": strengths,
        }

    def generate_report(self, candidate_name: str, gap_analysis: dict) -> str:
        """
        Generate a formatted text report for a candidate's skill gaps.

        Args:
            candidate_name: name of the candidate
            gap_analysis: output from analyze_gaps()

        Returns:
            Formatted string report
        """
        summary = gap_analysis["gap_summary"]
        lines = [
            "=" * 60,
            f"  SKILL GAP REPORT: {candidate_name.upper()}",
            "=" * 60,
            "",
            f"  Overall Fit: {summary['fit_percentage']}%"
            f"  |  Severity: {summary['severity']}",
            f"  Required Skills: {summary['matched_required']}/{summary['total_required_skills']} matched",
            "",
        ]

        # Strengths
        if gap_analysis["strengths"]:
            lines.append("  ✅ STRENGTHS (Matched Skills):")
            for item in gap_analysis["strengths"]:
                lines.append(f"     • {item['skill']} [{item['category']}]")
            lines.append("")

        # Critical gaps
        if gap_analysis["critical_gaps"]:
            lines.append("  ❌ CRITICAL GAPS (Required but Missing):")
            for item in gap_analysis["critical_gaps"]:
                lines.append(f"     • {item['skill']} [{item['category']}]")
                lines.append(f"       → {item['suggestion']}")
            lines.append("")

        # Nice-to-have gaps
        if gap_analysis["nice_to_have_gaps"]:
            lines.append("  ⚡ NICE-TO-HAVE GAPS (Preferred but Missing):")
            for item in gap_analysis["nice_to_have_gaps"]:
                lines.append(f"     • {item['skill']} [{item['category']}]")
                lines.append(f"       → {item['suggestion']}")
            lines.append("")

        if not gap_analysis["critical_gaps"] and not gap_analysis["nice_to_have_gaps"]:
            lines.append("  🎉 No skill gaps identified — excellent match!")
            lines.append("")

        lines.append("=" * 60)
        return "\n".join(lines)

    def generate_batch_report(
        self, candidates: list, gap_analyses: list
    ) -> str:
        """Generate reports for all candidates combined."""
        reports = []
        for name, analysis in zip(candidates, gap_analyses):
            reports.append(self.generate_report(name, analysis))
        return "\n\n".join(reports)
