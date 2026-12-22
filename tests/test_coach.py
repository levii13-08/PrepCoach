import unittest

from app.coaching.coach import build_learning_roadmap
from app.coaching.skill_gap import SkillEvidence, SkillGap, SkillGapReport
from app.config import COLLECTION_TECH_DOCS


class CoachTests(unittest.TestCase):
    def test_roadmap_keeps_only_technical_doc_resources(self):
        report = SkillGapReport(
            role="GENAI",
            missing=[
                SkillGap(
                    skill="RAG",
                    signal_key="rag",
                    status="missing",
                    evidence=[SkillEvidence(source="job_description", detail="JD requires RAG.")],
                )
            ],
        )

        def fake_retriever(query: str) -> list[dict]:
            self.assertEqual(query, "rag")
            return [
                {
                    "content": "RAG evaluation and retrieval grounding guide",
                    "collection": COLLECTION_TECH_DOCS,
                    "metadata": {
                        "doc_id": "tech-doc-1",
                        "title": "RAG Primer",
                        "source": "technical_docs/primer.txt",
                    },
                    "source": "vector",
                },
                {
                    "content": "Job posting text that should not be included",
                    "collection": "job_descriptions",
                    "metadata": {
                        "doc_id": "job-1",
                        "title": "JD",
                        "source": "jobs.csv",
                    },
                    "source": "vector",
                },
            ]

        roadmap = build_learning_roadmap(report, resource_retriever=fake_retriever)

        self.assertIn(COLLECTION_TECH_DOCS, roadmap.summary)
        self.assertEqual(len(roadmap.items), 1)
        self.assertEqual(len(roadmap.items[0].resources), 1)
        resource = roadmap.items[0].resources[0]
        self.assertEqual(resource.collection, COLLECTION_TECH_DOCS)
        self.assertEqual(resource.doc_id, "tech-doc-1")
        self.assertEqual(resource.title, "RAG Primer")

    def test_roadmap_falls_back_to_strong_skills_when_no_gaps(self):
        report = SkillGapReport(
            role="MLE",
            strong=[
                SkillGap(skill="PyTorch", signal_key="deep_learning", status="strong", score=8.7),
            ],
        )

        roadmap = build_learning_roadmap(report, resource_retriever=lambda _: [])

        self.assertEqual(len(roadmap.items), 1)
        self.assertEqual(roadmap.items[0].status, "strong")


if __name__ == "__main__":
    unittest.main()
