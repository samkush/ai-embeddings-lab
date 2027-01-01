
import OpenAI from "openai";

// Initialize OpenAI using the .env API key.
const client = new OpenAI();

/**
 * Calculate cosine similarity between
 * two embedding vectors.
 */
function cosineSimilarity(a, b) {

  // Validate that both vectors have
  // the same number of dimensions.
  if (a.length !== b.length) {
    throw new Error("Vector dimensions must match");
  }

  // Multiply corresponding vector elements
  // and add the results together.
  const dotProduct = a.reduce(
    (sum, value, index) =>
      sum + value * b[index],
    0
  );

  // Calculate the length of each vector.
  const magnitudeA = Math.hypot(...a);
  const magnitudeB = Math.hypot(...b);

  // Prevent division by zero.
  if (magnitudeA === 0 || magnitudeB === 0) {
    throw new Error("Zero vector is not allowed");
  }

  // Return cosine similarity.
  return dotProduct / (magnitudeA * magnitudeB);
}

/**
 * Main application function.
 */
async function main() {

  // Step 1: Define three sentences.
  const sentences = [
    // "Angular is a frontend framework",
    // "React is used to build user interfaces",
    // "I am planning a vacation in Goa"
    // next slot 

    "How can I optimize Angular performance?",
    "Use OnPush change detection and lazy loading",
    "How to prepare a chocolate cake?"

    
  ];

  // Step 2: Generate all three embeddings
  // in a single API request.
  const response = await client.embeddings.create({
    model: "text-embedding-3-small",
    input: sentences
  });

  // Step 3: Extract embeddings in input order.
  const [a, b, c] = response.data
    .sort((x, y) => x.index - y.index)
    .map(item => item.embedding);

  // Step 4: Calculate similarities.
  const ab = cosineSimilarity(a, b);
  const ac = cosineSimilarity(a, c);
  const bc = cosineSimilarity(b, c);

  // Step 5: Display results.
  console.log("Angular vs onPush:", ab.toFixed(4));

  console.log("Angular performance  vs coclate cake:", ac.toFixed(4));

  console.log("lazy loading  vs choclate:", bc.toFixed(4));

  // Step 6: Identify which pair is more related.
  if (ab > ac) {
    console.log(
      "Angular and onPush are more similar."
    );
  }

  // Step 7: Display API token usage.
  console.log("Tokens used:", response.usage.total_tokens);
}

// Execute the application and handle errors.
main().catch(error => {
  console.error("Error:", error.message);
  process.exitCode = 1;
});
