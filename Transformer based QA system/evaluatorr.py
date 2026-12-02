def recall_at_k(retrieved, ground_truth, k):

    recalls = []

    for qid in ground_truth:

        relevant = set(ground_truth[qid])
        retrieved_docs = set(retrieved[qid][:k])

        hits = len(relevant.intersection(retrieved_docs))

        recall = hits / len(relevant) if len(relevant) > 0 else 0

        recalls.append(recall)

    return sum(recalls) / len(recalls)

def precision_at_k(retrieved, ground_truth, k):

    precisions = []

    for qid in ground_truth:

        relevant = set(ground_truth[qid])
        retrieved_docs = retrieved[qid][:k]

        hits = sum(
            1 for doc in retrieved_docs
            if doc in relevant
        )

        precisions.append(hits / k)

    return sum(precisions) / len(precisions)

def mrr(retrieved, ground_truth):

    reciprocal_ranks = []

    for qid in ground_truth:

        relevant = set(ground_truth[qid])

        rank = 0

        for idx, doc_id in enumerate(retrieved[qid], start=1):

            if doc_id in relevant:
                rank = idx
                break

        reciprocal_ranks.append(
            1 / rank if rank > 0 else 0
        )

    return sum(reciprocal_ranks) / len(reciprocal_ranks)