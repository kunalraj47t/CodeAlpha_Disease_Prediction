// Match the two fitted pipeline branches. The forms require complete inputs.
export function predict(model, values) {
  const x = model.numeric.map((key, i) => {
    const n = values[key];
    if (!Number.isFinite(n)) throw new Error("Enter a number for " + model.labels[key]);
    return (n - model.means[i]) / model.scales[i];
  });
  for (const [key, levels] of Object.entries(model.categories)) {
    const code = levels.findIndex(v => String(v) === String(values[key]));
    if (code === -1) throw new Error("Check " + model.labels[key]);
    levels.forEach((_, i) => x.push(Number(i === code)));
  }
  // The RBF SVM uses distances to its support vectors. The logistic models
  // use a weighted sum directly. All three then apply sigmoid calibration.
  const terms = model.support ? model.support.map(vector => {
    const d2 = vector.reduce((sum, v, j) => sum + (x[j] - v) ** 2, 0);
    return Math.exp(-model.gamma * d2);
  }) : x;
  const score = terms.reduce((sum, t, i) => sum + model.weights[i] * t, model.intercept);
  const [a, b] = model.sigmoid;
  const probability = 1 / (1 + Math.exp(a * score + b));
  if (!Number.isFinite(probability)) throw new Error("Check the measurements.");
  return {probability, positive: probability >= model.threshold};
}
