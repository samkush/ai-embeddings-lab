
/**
 * Calculate cosine similarity between two
 * embedding vectors.
 *
 * @param {number[]} a - First vector
 * @param {number[]} b - Second vector
 * @returns {number} Similarity score
 */
export function cosineSimilarity(a, b) {

  // Both vectors must have equal dimensions.
  if (
    a.length === 0 ||
    a.length !== b.length
  ) {
    throw new Error("Invalid vector dimensions");
  }

  // Calculate the dot product.
  const dot = a.reduce(
    (sum, value, index) =>
      sum + value * b[index],
    0
  );

  // Calculate both vector magnitudes.
  const magnitudeA = Math.hypot(...a);
  const magnitudeB = Math.hypot(...b);

  // Prevent division by zero.
  if (magnitudeA === 0 || magnitudeB === 0) {
    throw new Error("Zero vector is not allowed");
  }

  // Normalize the dot product.
  return dot / (magnitudeA * magnitudeB);
}
