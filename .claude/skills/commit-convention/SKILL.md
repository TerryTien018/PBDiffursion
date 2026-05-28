---
name: commit-convention
description: Guidelines for writing Git commit messages to ensure they are clear, consistent, and informative.
---

# Git Commit Message Convention

Write clear and structured commit messages to make the version history easy to understand and track.

## Core Principles

1.  **Language**: Write commit messages in **English**.
2.  **Format**: Keep it concise and bulleted; each item should not exceed 15 English words.
3.  **Focus**: Describe "what" was done, rather than "how" it was done.
4.  **Level**: List the high-level features and major directions; avoid excessive detail.

## Commit Message Structure

### Basic Format
```
<Type>: <Subject>

<Body - Bullet Points>
- Feature 1
- Feature 2
- Feature 3
```

### Types

  - `feat`: A new feature
  - `fix`: A bug fix
  - `refactor`: A code change that neither fixes a bug nor adds a feature
  - `perf`: A code change that improves performance
  - `docs`: Documentation only changes
  - `test`: Adding missing tests or correcting existing tests
  - `chore`: Changes to the build process or auxiliary tools and libraries
  - `style`: Changes that do not affect the meaning of the code (white-space, formatting, missing semi-colons, etc.)

## Writing Guidelines

### Subject Line

  - **Concise and Clear**: Summarize the changes in 50 characters or less.
  - **Imperative Mood**: Use "Add", "Fix", "Update", "Refactor" (Do not use "Added", "Fixed").
  - **Capitalize First Letter**: Write "Add feature" instead of "add feature".
  - **No Period**: Do not end the subject line with a period.

### Body

  - **Bullet Points**: Use `-` or `*` to list key points.
  - **Word Limit**: Each item must not exceed 15 English words.
  - **Clear Categorization**: Group related features together.
  - **Avoid Redundancy**: Remove unnecessary articles like "the", "a", "an".

### Examples

####  Good Commit Message

```
feat: Add OTC stock data support

Features:
- TPEx API integration
- Emerging stock filtering
- Independent rate limiting
- Network error handling
- Test file organization
```

#### Bad Commit Message

```
Add new features

- Added API integration for TPEx to fetch OTC stock data
- Added a filtering mechanism for emerging companies
- Moved all test files to the tests directory
```

Issues:

1.  Descriptions are too long (exceeding 15 words).
2.  Uses the past tense (should use imperative mood).

## Feature Category Suggestions

### High-Level Categories

  - **Data Source**: New data sources
  - **API Integration**: API connections
  - **Error Handling**: Handling of errors and exceptions
  - **Performance**: Performance optimizations
  - **Data Quality**: Improvements to data quality
  - **Testing**: Test-related changes
  - **Documentation**: Updates to documentation
  - **Configuration**: Management of settings

### Recommended Verbs

  - `Add` - Add a new feature
  - `Implement` - Implement a mechanism
  - `Support` - Support a characteristic
  - `Improve` - Improve a function
  - `Fix` - Fix an issue
  - `Optimize` - Optimize performance
  - `Refactor` - Refactor code
  - `Update` - Update content
  - `Remove` - Remove a feature
  - `Enhance` - Enhance a function

## Actual Writing Process

### Step 1: Identify the Change Type

Review `git status` and `git diff` to determine the primary type of change:

  - New feature? → `feat`
  - Bug fix? → `fix`
  - Performance improvement? → `perf`
  - Refactoring? → `refactor`

### Step 2: Distill Core Features
Summarize all changes into 3-7 high-level feature points:
```
Change List              →  Core Feature
-------------------------
tpex_api.py (added)      →  TPEx API integration
stock_list.py (modified) →  Emerging stock filtering
fetcher.py (modified)    →  Network error handling
tests/ (organized)       →  Test file organization
```

### Step 3: Streamline Descriptions
Ensure each description does not exceed 15 words:
```
✗ "Add support for fetching OTC stock data from TPEx" (10 words)
✓ "TPEx API integration" (3 words) ✓

✗ "Filter out emerging and pioneer stocks from OTC list" (10 words)
✓ "Emerging stock filtering" (3 words) ✓

✗ "Distinguish network errors from empty data responses" (8 words)
✓ "Network error handling" (3 words) ✓
```

### Step 4: Assemble the Message
```bash
git commit -m "feat: Add OTC stock data support

Features:
- TPEx API integration
- Emerging stock filtering
- Independent rate limiting
- Network error handling
- Test file reorganization

Architecture:
- Year-partitioned storage
- Smart skip mechanism
- Price adjustment system"
```

## How to Execute Multi-Line Commits

### Using a Heredoc
```bash
git commit -F- <<EOF
feat: Add OTC stock data support

Features:
- TPEx API integration
- Emerging stock filtering
- Independent rate limiting
EOF
```

## Checklist

After writing the commit message, verify:
- [ ] Written in English
- [ ] Type is correct (e.g., feat, fix, refactor)
- [ ] Subject is under 50 characters
- [ ] Uses imperative verbs
- [ ] Each bullet point is under 15 words
- [ ] Bullet points are clear and logically grouped
- [ ] Avoids excessive technical details

## Summary

**A Good Commit Message**：
- Clearly explains what was done.
- Is concise and impactful, with items under 15 words.
- Is written in English to facilitate international collaboration.
- Is structured and easy to scan.
- Focuses on high-level features, not implementation details.

**Goal**: Ensure anyone can quickly understand the project's evolution by looking at the commit history.
