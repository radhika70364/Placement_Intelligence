
-- ============================================
-- 05. ROLE ANALYSIS
-- Placement Intelligence System
-- ============================================


-- 1. Number of placed students by job role

SELECT
    role,
    COUNT(*) AS students_placed
FROM placements
WHERE placement_status = 'Placed'
  AND role IS NOT NULL
GROUP BY role
ORDER BY students_placed DESC;


-- 2. Average salary by job role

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


-- 3. Required skills and their importance by role

SELECT
    role,
    skill,
    importance
FROM role_requirements
ORDER BY role, importance DESC;


-- 4. Student skill coverage by job role

SELECT
    s.student_id,
    rr.role,
    COUNT(DISTINCT rr.skill) AS total_required_skills,

    COUNT(
        DISTINCT CASE
            WHEN ss.student_id IS NOT NULL
            THEN rr.skill
        END
    ) AS skills_possessed,

    ROUND(
        COUNT(
            DISTINCT CASE
                WHEN ss.student_id IS NOT NULL
                THEN rr.skill
            END
        ) * 100.0 /
        COUNT(DISTINCT rr.skill),
        2
    ) AS skill_coverage_percentage

FROM students s

CROSS JOIN role_requirements rr

LEFT JOIN student_skills ss
    ON ss.student_id = s.student_id
   AND LOWER(TRIM(ss.skill)) = LOWER(TRIM(rr.skill))

GROUP BY
    s.student_id,
    rr.role

ORDER BY
    s.student_id,
    skill_coverage_percentage DESC;


-- 5. Most frequently missing skills by role

SELECT
    rr.role,
    rr.skill,
    rr.importance,

    COUNT(DISTINCT s.student_id) AS total_students,

    COUNT(
        DISTINCT CASE
            WHEN ss.student_id IS NULL
            THEN s.student_id
        END
    ) AS students_missing_skill,

    ROUND(
        COUNT(
            DISTINCT CASE
                WHEN ss.student_id IS NULL
                THEN s.student_id
            END
        ) * 100.0 /
        COUNT(DISTINCT s.student_id),
        2
    ) AS missing_skill_percentage

FROM students s

CROSS JOIN role_requirements rr

LEFT JOIN student_skills ss
    ON ss.student_id = s.student_id
   AND LOWER(TRIM(ss.skill)) = LOWER(TRIM(rr.skill))

GROUP BY
    rr.role,
    rr.skill,
    rr.importance

ORDER BY
    rr.role,
    missing_skill_percentage DESC,
    rr.importance DESC;


-- 6. Weighted skill coverage by student and role

SELECT
    s.student_id,
    rr.role,

    ROUND(
        SUM(
            CASE
                WHEN EXISTS (
                    SELECT 1
                    FROM student_skills ss
                    WHERE ss.student_id = s.student_id
                      AND LOWER(TRIM(ss.skill)) =
                          LOWER(TRIM(rr.skill))
                )
                THEN rr.importance
                ELSE 0
            END
        ) * 100.0 / SUM(rr.importance),
        2
    ) AS weighted_skill_coverage,

    ROUND(
        100.0 -
        SUM(
            CASE
                WHEN EXISTS (
                    SELECT 1
                    FROM student_skills ss
                    WHERE ss.student_id = s.student_id
                      AND LOWER(TRIM(ss.skill)) =
                          LOWER(TRIM(rr.skill))
                )
                THEN rr.importance
                ELSE 0
            END
        ) * 100.0 / SUM(rr.importance),
        2
    ) AS weighted_skill_gap

FROM students s

CROSS JOIN (
    SELECT DISTINCT role
    FROM role_requirements
) roles

JOIN role_requirements rr
    ON rr.role = roles.role

GROUP BY
    s.student_id,
    rr.role

ORDER BY
    s.student_id,
    weighted_skill_coverage DESC;


-- 7. Best-matching role for each student

WITH role_coverage AS (
    SELECT
        s.student_id,
        rr.role,

        ROUND(
            SUM(
                CASE
                    WHEN EXISTS (
                        SELECT 1
                        FROM student_skills ss
                        WHERE ss.student_id = s.student_id
                          AND LOWER(TRIM(ss.skill)) =
                              LOWER(TRIM(rr.skill))
                    )
                    THEN rr.importance
                    ELSE 0
                END
            ) * 100.0 / SUM(rr.importance),
            2
        ) AS weighted_skill_coverage

    FROM students s

    CROSS JOIN role_requirements rr

    GROUP BY
        s.student_id,
        rr.role
),

ranked_roles AS (
    SELECT
        student_id,
        role,
        weighted_skill_coverage,

        ROW_NUMBER() OVER (
            PARTITION BY student_id
            ORDER BY
                weighted_skill_coverage DESC,
                role ASC
        ) AS role_rank

    FROM role_coverage
)

SELECT
    student_id,
    role AS best_matching_role,
    weighted_skill_coverage
FROM ranked_roles
WHERE role_rank = 1
ORDER BY student_id;