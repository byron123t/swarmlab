import unittest

from swarmlab.text import cosine, hashed_embedding, sentiment


class TextTest(unittest.TestCase):
    def test_embedding_is_deterministic_and_semantic_overlap_scores_higher(self):
        transit = hashed_embedding("reliable transit buses and trains")
        related = hashed_embedding("transit buses improve reliability")
        unrelated = hashed_embedding("orchards apples rainfall")
        self.assertEqual(transit, hashed_embedding("reliable transit buses and trains"))
        self.assertGreater(cosine(transit, related), cosine(transit, unrelated))

    def test_sentiment_is_inspectable(self):
        self.assertGreater(sentiment("a good safe benefit"), 0)
        self.assertLess(sentiment("a bad unfair risk"), 0)
        self.assertEqual(sentiment("transit schedule"), 0)


if __name__ == "__main__":
    unittest.main()

