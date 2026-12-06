-- =========================================
-- PLACEMENT INTELLIGENCE SYSTEM
-- SKILL ANALYSIS
-- =========================================

USE placement_intelligence;


-- 1. Most common skills among students

SELECT
    skill,
    COUNT(*) AS student_count
FROM student_skills
GROUP BY skill
ORDER BY student_count DESC;


-- 2. Skill distribution by proficiency

SELECT
    skill,
    proficiency,
    COUNT(*) AS student_count
FROM student_skills
GROUP BY skill, proficiency
ORDER BY skill, proficiency;


-- 3. Placement rate for students having each skill

SELECT
    ss.skill,

    COUNT(DISTINCT ss.student_id) AS students_with_skill,

    SUM(
        CASE
            WHEN p.placement_status = 'Placed'
            THEN 1
            ELSE 0
        END
    ) AS placed_students,

    ROUND(
        SUM(
            CASE
                WHEN p.placement_status = 'Placed'
                THEN 1
            ELSE 0
        END
        ) * 100.0 /
        COUNT(DISTINCT ss.student_id),
        2
    ) AS placement_rate

FROM student_skills ss

JOIN placements p
    ON ss.student_id = p.student_id

GROUP BY ss.skill

ORDER BY placement_rate DESC;


-- 4. Placement rate by proficiency level

SELECT
    ss.proficiency,

    COUNT(DISTINCT ss.student_id) AS students,

    SUM(
        CASE
            WHEN p.placement_status = 'Placed'
            THEN 1
            ELSE 0
        END
    ) AS placed_students,

    ROUND(
        SUM(
            CASE
                WHEN p.placement_status = 'Placed'
                THEN 1
                ELSE 0
            END
        ) * 100.0 /
        COUNT(DISTINCT ss.student_id),
        2
    ) AS placement_rate

FROM student_skills ss

JOIN placements p
    ON ss.student_id = p.student_id

GROUP BY ss.proficiency

ORDER BY
    CASE
        WHEN ss.proficiency = 'Basic' THEN 1
        WHEN ss.proficiency = 'Intermediate' THEN 2
        WHEN ss.proficiency = 'Advanced' THEN 3
    END;


-- 5. Average number of skills by placement status

SELECT
    p.placement_status,

    COUNT(DISTINCT p.student_id) AS students,

    ROUND(
        COUNT(ss.skill) * 1.0 /
        COUNT(DISTINCT p.student_id),
        2
    ) AS average_skills

FROM placements p

LEFT JOIN student_skills ss
    ON p.student_id = ss.student_id

GROUP BY p.placement_status;


-- 6. Students with high number of skills

SELECT
    CASE
        WHEN skill_count <= 4 THEN '1-4 Skills'
        WHEN skill_count <= 7 THEN '5-7 Skills'
        ELSE '8-10 Skills'
    END AS skill_range,

    COUNT(*) AS students,

    SUM(
        CASE
            WHEN placement_status = 'Placed'
            THEN 1
            ELSE 0
        END
    ) AS placed_students,

    ROUND(
        SUM(
            CASE
                WHEN placement_status = 'Placed'
                THEN 1
                ELSE 0
            END
        ) * 100.0 / COUNT(*),
        2
    ) AS placement_rate

FROM
(
    SELECT
        p.student_id,
        p.placement_status,
        COUNT(ss.skill) AS skill_count
    FROM placements p
    LEFT JOIN student_skills ss
        ON p.student_id = ss.student_id
    GROUP BY
        p.student_id,
        p.placement_status
) AS student_skill_counts

GROUP BY
    CASE
        WHEN skill_count <= 4 THEN '1-4 Skills'
        WHEN skill_count <= 7 THEN '5-7 Skills'
        ELSE '8-10 Skills'
    END

ORDER BY skill_range;


-- 7. Role requirements

SELECT
    role,
    skill,
    importance
FROM role_requirements
ORDER BY role, importance DESC;