-- 1. Diagnosis distribution
SELECT diagnosis, COUNT(*) AS sample_count
FROM breast_cancer
GROUP BY diagnosis;

-- 2. Average measurements by diagnosis
SELECT diagnosis,
       ROUND(AVG(radius_mean), 3) AS avg_radius,
       ROUND(AVG(area_mean), 3) AS avg_area,
       ROUND(AVG(perimeter_mean), 3) AS avg_perimeter
FROM breast_cancer
GROUP BY diagnosis;

-- 3. Five malignant samples with the largest mean radius
SELECT radius_mean, area_mean, perimeter_mean
FROM breast_cancer
WHERE diagnosis = 1
ORDER BY radius_mean DESC
LIMIT 5;

-- 4. Overall descriptive statistics
SELECT COUNT(*) AS total_samples,
       ROUND(AVG(area_mean), 3) AS avg_area,
       MIN(area_mean) AS min_area,
       MAX(area_mean) AS max_area,
       ROUND(SUM(area_mean), 3) AS total_area
FROM breast_cancer;
