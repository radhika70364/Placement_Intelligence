-- ============================================
-- 04. SALARY ANALYSIS
-- Placement Intelligence System
-- ============================================

USE placement_intelligence;

-- 1. Overall salary statistics for placed students

SELECT
    COUNT(*) AS placed_students_with_salary,
    ROUND(AVG(salary), 2) AS average_salary,
    MIN(salary) AS minimum_salary,
    MAX(salary) AS maximum_salary,
    ROUND(STDDEV(salary), 2) AS salary_std_deviation
FROM placements
WHERE placement_status = 'Placed'
  AND salary IS NOT NULL;


-- 2. Salary distribution by salary range

SELECT
    CASE
        WHEN salary < 300000 THEN 'Below 3 LPA'
        WHEN salary < 500000 THEN '3-5 LPA'
        WHEN salary < 800000 THEN '5-8 LPA'
        WHEN salary < 1200000 THEN '8-12 LPA'
        ELSE '12 LPA and above'
    END AS salary_range,

    COUNT(*) AS student_count

FROM placements
WHERE placement_status = 'Placed'
  AND salary IS NOT NULL

GROUP BY
    CASE
        WHEN salary < 300000 THEN 'Below 3 LPA'
        WHEN salary < 500000 THEN '3-5 LPA'
        WHEN salary < 800000 THEN '5-8 LPA'
        WHEN salary < 1200000 THEN '8-12 LPA'
        ELSE '12 LPA and above'
    END

ORDER BY MIN(salary);


-- 3. Average salary by company

SELECT
    company,
    COUNT(*) AS students_placed,
    ROUND(AVG(salary), 2) AS average_salary,
    MAX(salary) AS highest_salary

FROM placements
WHERE placement_status = 'Placed'
  AND salary IS NOT NULL
  AND company IS NOT NULL

GROUP BY company
HAVING COUNT(*) >= 5
ORDER BY average_salary DESC;


-- 4. Average salary by job role

SELECT
    role,
    COUNT(*) AS students_placed,
    ROUND(AVG(salary), 2) AS average_salary,
    MIN(salary) AS minimum_salary,
    MAX(salary) AS maximum_salary

FROM placements
WHERE placement_status = 'Placed'
  AND salary IS NOT NULL
  AND role IS NOT NULL

GROUP BY role
ORDER BY average_salary DESC;


-- 5. Salary comparison by CGPA category

SELECT
    CASE
        WHEN s.cgpa < 6.0 THEN 'Below 6.0'
        WHEN s.cgpa < 7.0 THEN '6.0-6.99'
        WHEN s.cgpa < 8.0 THEN '7.0-7.99'
        ELSE '8.0 and above'
    END AS cgpa_category,

    COUNT(*) AS students_placed,
    ROUND(AVG(p.salary), 2) AS average_salary

FROM students s
JOIN placements p
    ON s.student_id = p.student_id

WHERE p.placement_status = 'Placed'
  AND p.salary IS NOT NULL
  AND s.cgpa IS NOT NULL

GROUP BY
    CASE
        WHEN s.cgpa < 6.0 THEN 'Below 6.0'
        WHEN s.cgpa < 7.0 THEN '6.0-6.99'
        WHEN s.cgpa < 8.0 THEN '7.0-7.99'
        ELSE '8.0 and above'
    END

ORDER BY MIN(s.cgpa);


-- 6. Salary comparison by aptitude score

SELECT
    CASE
        WHEN s.aptitude_score < 40 THEN 'Below 40'
        WHEN s.aptitude_score < 60 THEN '40-59.99'
        WHEN s.aptitude_score < 80 THEN '60-79.99'
        ELSE '80 and above'
    END AS aptitude_category,

    COUNT(*) AS students_placed,
    ROUND(AVG(p.salary), 2) AS average_salary

FROM students s
JOIN placements p
    ON s.student_id = p.student_id

WHERE p.placement_status = 'Placed'
  AND p.salary IS NOT NULL
  AND s.aptitude_score IS NOT NULL

GROUP BY
    CASE
        WHEN s.aptitude_score < 40 THEN 'Below 40'
        WHEN s.aptitude_score < 60 THEN '40-59.99'
        WHEN s.aptitude_score < 80 THEN '60-79.99'
        ELSE '80 and above'
    END

ORDER BY MIN(s.aptitude_score);


-- 7. Salary comparison by number of backlogs

SELECT
    CASE
        WHEN s.backlogs = 0 THEN 'No Backlogs'
        WHEN s.backlogs = 1 THEN '1 Backlog'
        ELSE '2 or More Backlogs'
    END AS backlog_category,

    COUNT(*) AS students_placed,
    ROUND(AVG(p.salary), 2) AS average_salary

FROM students s
JOIN placements p
    ON s.student_id = p.student_id

WHERE p.placement_status = 'Placed'
  AND p.salary IS NOT NULL
  AND s.backlogs IS NOT NULL

GROUP BY
    CASE
        WHEN s.backlogs = 0 THEN 'No Backlogs'
        WHEN s.backlogs = 1 THEN '1 Backlog'
        ELSE '2 or More Backlogs'
    END

ORDER BY MIN(s.backlogs);



