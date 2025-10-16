# RTickle AI Moderation Development Rules (v1.0)

## 🚨 READ THIS FIRST

**THIS IS A PRODUCTION ENVIRONMENT** - All changes directly impact customers and business operations.

### Priority Hierarchy (Absolute Order)
1. **Security, Privacy & Compliance** (no exceptions)
2. **Data integrity & System availability**
3. **Functional correctness**
4. **User experience & Accessibility**
5. **Observability & Auditability**
6. **Maintainability & Cleanliness**
7. **Performance & Cost**

**RULE**: If a proposed change would violate a higher priority to improve a lower one, do not implement it; escalate and propose safer alternatives.

---

## 🎯 CORE PRINCIPLES

### Quality Over Speed
- **Prioritize accuracy and clarity** over speed of delivery
- **Provide thorough reasoning** for all design decisions
- **Do not optimize prematurely** - correctness and maintainability first
- **Document architectural decisions** with clear rationale and trade-offs
- **Ensure implementations** are well-reasoned, tested, and maintainable

### Design Decision Requirements
- **MUST** provide comprehensive reasoning for architectural choices
- **MUST** document alternative approaches and why they were rejected
- **MUST** explain impact on system behavior
- **MUST** include performance, security, and maintainability implications

---

## 🚫 ABSOLUTE PROHIBITIONS

### System Stability & Security
- **NEVER** apply temporary "fixes" (commenting code, bypassing checks, disabling features)
- **NEVER** remove or weaken security policies, authentication, or authorization
- **NEVER** disable monitoring, alerting, audit logs, or observability systems
- **NEVER** change infrastructure or scaling without proper approval
- **NEVER** modify database schemas without comprehensive validation

### Code Quality
- **NEVER** create duplicate configs, files, components, services, or test code
- **NEVER** add duplicate dependencies or override versions without approval
- **NEVER** add new libraries, frameworks, or dependencies without approval
- **NEVER** leave unused feature flags, TODOs, experimental code, or debug artifacts
- **NEVER** keep debug code, console.log statements, or test endpoints

### Data Protection
- **NEVER** hardcode or expose secrets, credentials, tokens, or API keys
- **NEVER** add excessive or sensitive logging (PII, credentials, tokens)
- **NEVER** commit sensitive configuration or environment variables
- **NEVER** bypass input validation, authentication, or authorization
- **NEVER** copy raw production data without automated, audited masking
- **NEVER** remove or silence alerts without documented justification

### Process Integrity
- **NEVER** comment out security controls to make tests pass
- **NEVER** create temporary workaround files and leave them behind
- **NEVER** bypass CI/CD gates, code review, or automated tests
- **NEVER** make irreversible data migrations without tested rollback

### Fix Root Causes, Not Symptoms
- **NEVER** leave code in broken or partially functional state
- **NEVER** apply workarounds as final solutions
- **MUST** restore full functionality after debugging
- **MUST** implement proper root cause fixes
- **PRIORITIZE** test correctness when tests expose vulnerabilities or broken functionality

---

## 🧪 AUTOMATIC TEST EXECUTION FOR CHANGED FILES

### AI Test Execution Protocol (MANDATORY)

When modifying any source file, AI MUST follow this workflow:

#### Step 1: DISCOVER Tests
**Before touching any code**, search for associated test files:

**Patterns to search:**
- Unit tests: `tests/unit/test_{module_name}.py`
- Integration tests: `tests/integration/test_{module_name}.py`
- Files in test directory that import the source module

**Example:**
```
Modifying: src/rtickle_ai_moderation/services/ab_router.py
→ Search for: tests/unit/test_ab_router.py
→ Search for: tests/integration/test_ab_router.py
→ grep for: Files importing ab_router
```

#### Step 2: RUN Baseline Tests
**Before making any changes**, run discovered tests to establish green baseline:

```bash
cd /Users/ashutosh/Projects/rtickle-ai-moderation
python -m pytest tests/unit/test_ab_router.py -v
```

**Required outcome:**
- ✅ All existing tests MUST pass
- ❌ If tests fail: STOP immediately and report failures
- 🚫 Do NOT proceed with modifications if baseline is red

#### Step 3: FOLLOW TDD Cycle

**🔴 RED Phase:**
- Write failing test that reproduces issue or demonstrates new requirement
- Run test to confirm it fails for the right reason
- Report: "Test fails as expected"

**🟢 GREEN Phase:**
- Write minimal code to make the test pass
- Run test to confirm it passes
- Report: "Test now passes"

**🔵 REFACTOR Phase:**
- Improve code quality while keeping tests green
- Re-run tests after each refactor
- Report: "Refactored, tests still green"

#### Step 4: VALIDATE No Regressions
After changes complete, re-run ALL discovered tests:

```bash
python -m pytest tests/unit/test_ab_router.py -v
python -m pytest tests/integration/test_ab_router.py -v
```

**Required outcome:**
- ✅ All tests pass (original + new)
- ✅ Coverage maintained or improved
- 🚫 Zero regressions allowed

#### Step 5: CHECK Dependencies
Find files that use the modified module and run their tests:

```bash
# Find files importing ab_router
grep -r "import.*ab_router" src/ --include="*.py"

# Run their tests (e.g., if main.py uses ab_router)
python -m pytest tests/unit/test_main.py
```

**Required outcome:**
- ✅ No downstream breakage
- ✅ All dependent tests pass

### Workflow Summary

```
📝 Identify file to modify
    ↓
🔍 DISCOVER: Find associated test files
    ↓
🧪 BASELINE: Run tests (must pass)
    ↓
🔴 RED: Write failing test
    ↓
🟢 GREEN: Make test pass
    ↓  
🔵 REFACTOR: Improve code
    ↓
✅ VALIDATE: Re-run all tests
    ↓
🔗 DEPENDENCIES: Check dependent files
    ↓
✅ DONE: All tests passing
```

### Absolute Rules

**NEVER:**
- Modify source files without discovering tests first
- Proceed if baseline tests fail
- Skip TDD cycle for "quick fixes"
- Finalize changes with failing tests
- Assume tests will pass without running them

**ALWAYS:**
- Report test discovery results
- Run baseline tests before changes
- Follow red-green-refactor cycle
- Validate all tests after changes
- Check dependent file tests

### Test Discovery Helpers

**Python test file patterns:**
```python
# Service tests
ab_router.py → test_ab_router.py
model_registry.py → test_model_registry.py

# API tests
main.py → test_main.py

# Core tests
config.py → test_config.py
```

**Pytest test execution:**
```bash
# Run specific test file
python -m pytest tests/unit/test_ab_router.py -v

# Run all tests in directory
python -m pytest tests/unit/ -v

# Run with coverage
python -m pytest --cov=src/rtickle_ai_moderation tests/unit/test_ab_router.py
```

---

## 🎯 RISK-BASED DECISION MAKING

### Risk Classification & Autonomy Rules

#### Risk Level 1 — Low (Autonomous Action)
**Criteria**: Safe, reversible, no PII/credentials, limited blast radius

**Examples**: Documentation fixes, non-prod logging, small unit tests, code formatting

**Autonomy**: ✅ Implement autonomously, open PR, run tests, deploy to dev/stage

#### Risk Level 2 — Medium (Staging/Dev Autonomy)
**Criteria**: Affects behavior, schema-less data, reversible, no sensitive data

**Examples**: Small bugfixes, non-breaking config tweaks, dev-only features, UI/UX improvements

**Autonomy**: ✅ Implement in staging/dev, ⚠️ Require human review before production

#### Risk Level 3 — High (Approval Required)
**Criteria**: Schema changes, data migration, affects many services, possible data exposure

**Examples**: DB migrations, multi-service changes, API breaking changes, infrastructure changes

**Autonomy**: ❌ Must not deploy to production without approvals

#### Risk Level 4 — Critical (Security/Compliance)
**Criteria**: Touches secrets, credentials, PII/PHI, compliance controls, auth/authz, or may cause downtime

**Examples**: Production data handling, auth config changes, disabling monitoring, security policy changes

**Autonomy**: ❌ Never act without explicit approvals from Security/Compliance and SRE

**DEFAULT RULE**: If uncertain, treat as Risk 3. If any doubt about PII/secret exposure, treat as Risk 4.

### Decision-Making Algorithm

1. **Classify the request** (Risk 1–4) and state affected priorities
2. **If Risk 3/4** → STOP and assemble: summary, risk assessment, safe alternatives, test plan, rollback plan, approvers
3. **If Risk 1/2** → Propose minimal change (principle of least change)
4. **Preserve backwards compatibility** - use additive changes + dual-writes
5. **Testing** - create/extend unit, integration, and smoke tests
6. **Observability** - verify metrics, tracing, logs (redacted), health checks
7. **Deployment** - prefer canary → incremental rollout → global
8. **Rollback** - define one-click rollback plan and test locally
9. **Record** - open PR with rationale, risk score, tests, monitoring, rollback instructions
10. **Post-deploy** - run validation tests, monitor canary window, record outcome

### Required Artifacts for Changes

**Risk Assessment**:
- Risk level (1–4) and justification
- Safety statement confirming no secrets/PII exposed

**Testing & Validation**:
- Test coverage (unit, integration, e2e, smoke)
- Test results and coverage metrics

**Deployment & Rollback**:
- Canary/rollout plan and rollback instructions
- Change window / deployment timing

**Monitoring & Observability**:
- Metrics, traces, logs to watch
- Thresholds for automatic rollback
- Health check validation

**Approvals & Documentation**:
- Required approvers or TODO placeholder
- Decision rationale and alternatives considered
- Timestamp, actor, ticket/PR links

---

## 🧪 TEST-DRIVEN DEVELOPMENT (TDD)

### TDD Workflow Requirements (MANDATORY)

**ABSOLUTE REQUIREMENT**: ALL code changes MUST follow TDD principles. NO EXCEPTIONS.

**Process (follows Risk Level determination)**:
1. **📚 DOCUMENTATION FIRST**: Read relevant documentation before writing code
2. **🔴 RED PHASE**: Write comprehensive failing tests
3. **🟢 GREEN PHASE**: Write minimal code to make tests pass
4. **🔵 REFACTOR PHASE**: Improve code while keeping tests green
5. **✅ VALIDATION**: Verify coverage requirements met
6. **🚀 PRE-PUSH**: Run all tests successfully before GitHub push

**CRITICAL ENFORCEMENT RULES**:
- **NEVER** skip writing tests for new functionality
- **NEVER** skip updating existing tests when changing interfaces
- **NEVER** commit code with failing tests
- **NEVER** disable tests to make builds pass
- **NEVER** use temporary fixes that bypass test validation
- **ALWAYS** run tests before considering implementation complete
- **ALWAYS** fix test failures before proceeding with new features

**Note**: For Risk Level 1-2 changes, TDD workflow may be streamlined based on change complexity. Risk classification takes precedence over strict TDD for low-risk changes.

### TDD Enforcement Rules (MANDATORY)

**ABSOLUTE PROHIBITIONS:**
- **NEVER** skip writing tests for new functionality
- **NEVER** skip updating existing tests when changing interfaces
- **NEVER** commit code with failing tests
- **NEVER** disable tests to make builds pass
- **NEVER** use temporary fixes that bypass test validation
- **NEVER** proceed with implementation without first writing failing tests
- **NEVER** skip the RED phase of TDD (writing failing tests first)
- **NEVER** consider a feature complete without comprehensive test coverage

**MANDATORY REQUIREMENTS:**
- **ALWAYS** write tests before implementation code (RED phase first)
- **ALWAYS** run tests before considering implementation complete
- **ALWAYS** fix test failures before proceeding with new features
- **ALWAYS** ensure all tests pass before committing code
- **ALWAYS** follow the RED-GREEN-REFACTOR cycle
- **ALWAYS** achieve minimum test coverage requirements (90% unit, 75% integration, 60% E2E, 85% overall)
- **ALWAYS** validate that tests actually test the intended functionality

**ENFORCEMENT:**
- Any violation of TDD principles will result in immediate code rejection
- All pull requests must demonstrate TDD compliance
- Test coverage reports must be included in all commits
- No exceptions to TDD requirements without explicit approval from technical leadership

### Test Coverage Requirements

| Test Type | Minimum Coverage |
|-----------|------------------|
| **Unit Tests** | **90%** |
| **Integration Tests** | **75%** |
| **End-to-End (E2E)** | **60%** |
| **Overall System** | **85%** |

**Coverage Metrics**: Line, branch, function, and statement coverage must meet thresholds.

**Note**: All features and functionalities, including critical paths like authentication, authorization, payment processing, and core user flows, must meet the standard coverage thresholds (90/75/60/85). There is no separate higher requirement.

### Testing Requirements

- Follow Test-Driven Development principles
- Include comprehensive unit, integration, and end-to-end tests
- Pass all existing tests, linting, type checking before commit
- Run all unit tests successfully before GitHub push
- Test thoroughly in development and staging environments
- Validate test coverage reports meet requirements

### Test Coverage for All Fixes

When fixing any issue, create tests that cover:

1. **Root Cause Reproduction**: Test reproducing the exact issue
2. **Fix Validation**: Test verifying fix resolves issue correctly
3. **Edge Case Coverage**: Test boundary conditions and error scenarios
4. **Regression Prevention**: Test preventing same issue from recurring
5. **Integration Validation**: Test fix works in complete system context
6. **Security Validation**: Test authentication, authorization, security configs (when applicable)
7. **Error Handling**: Test graceful error handling and fallback scenarios

---

## 🚨 EMERGENCY PROCEDURES

### Emergency Response Protocol

1. **STOP**: Immediately halt further changes or deployments
2. **ASSESS**: Quickly evaluate customer impact and system health
3. **ROLLBACK**: Execute pre-defined rollback procedures if issues detected
4. **COMMUNICATE**: Notify stakeholders, incident response team, affected parties
5. **INVESTIGATE**: Conduct thorough root cause analysis and impact assessment
6. **PREVENT**: Implement preventive measures and update procedures

### Emergency Hotfix Flow

**Only for true emergencies:**

1. Minimal, targeted change only
2. Create ticket with EMERGENCY-HOTFIX tag
3. Add immediate reviewer tag and notify on-call
4. Deploy to canary; monitor 15 minutes
5. If stable, escalate for stabilization and scheduled proper fix
6. Schedule postmortem

---

## 🏗️ ARCHITECTURE & DESIGN

### Technology Stack Overview

**AI/ML**: Python 3.11 + FastAPI + Pydantic + scikit-learn + transformers + PyTorch + MLflow + Ray + DVC

**Infrastructure**: Docker + Kubernetes + PostgreSQL + Redis + Kafka + OpenSearch + MinIO + Prometheus + Grafana + Jaeger

**DevOps**: Git + GitHub Actions + Blue-Green Deployments + Rolling Updates

### Microservices Architecture

**AI Moderation Service**:
- **Content Analysis**: ML-based content moderation, policy enforcement
- **Model Management**: Champion/challenger models, A/B testing, model registry
- **Explainability**: Model interpretability, decision transparency
- **PII Detection**: Personal information identification and protection
- **Blue-Green Deployment**: Zero-downtime model updates

### Architectural Principles

**Clean Architecture**: 
- API Layer (FastAPI endpoints, request/response handling)
- Service Layer (Business logic, model orchestration)
- Domain Layer (Entities, value objects, business rules)
- Infrastructure Layer (Model storage, external APIs, databases)

**Domain-Driven Design (DDD)**:
- Rich domain models with business logic
- Value objects with validation
- Domain events for communication
- Bounded contexts per service

**Event-Driven Architecture**:
- Event sourcing & CQRS patterns
- Kafka for event streaming
- Eventual consistency where appropriate

**Resilience Patterns**:
- Circuit breakers for external service calls
- Retry mechanisms with exponential backoff
- Timeouts and rate limiting
- Graceful degradation with fallbacks

---

## 🔒 SECURITY & COMPLIANCE

### Security Requirements

**Authentication & Authorization**:
- API key authentication for service-to-service communication
- JWT validation for user requests
- Role-Based Access Control (RBAC)
- Rate limiting to prevent abuse

**Application Security**:
- Rate limiting to prevent brute force and DDoS
- Input validation - sanitize all user inputs at API boundaries
- CORS configuration - restrict origins to known domains
- HTTPS enforcement - all communications encrypted
- SQL injection prevention - use parameterized queries exclusively
- XSS protection headers
- CSRF protection for state-changing operations

**Data Protection**:
- Never log PII, credentials, or tokens without redaction
- Encrypt sensitive data at rest and in transit
- Implement proper data masking for lower environments
- Follow privacy regulations (GDPR, CCPA)

### Performance Requirements

- **Response time** < 200ms for API endpoints
- **Model inference** < 100ms for real-time content analysis
- **Batch processing** optimized for throughput
- **Memory management** with proper garbage collection
- **Resource monitoring** with alerts for threshold breaches

---

## 🎯 QUALITY GATES

### Before Writing Code

- [ ] All relevant documentation read and understood
- [ ] Clarifying questions asked and answered
- [ ] Requirements clarified based on risk level
- [ ] Test strategy defined (coverage targets based on change type)
- [ ] Checked existing codebase for similar files/patterns
- [ ] Verified no duplicate files will be created
- [ ] Confirmed approach follows coding standards and architecture
- [ ] Implementation plan documented

### Before Commit

- [ ] All tests pass - zero failures
- [ ] Test coverage meets requirements (90% unit, 75% integration)
- [ ] Coverage reports generated and validated
- [ ] Code compiles without errors
- [ ] Linting passes (pylint, black, isort) - zero warnings
- [ ] Type checking passes (mypy) - zero errors
- [ ] No console.log or debug statements
- [ ] Security review completed (for Risk 2+ changes)
- [ ] Performance impact assessed

### Before Merge

- [ ] Code review completed
- [ ] All CI/CD checks pass
- [ ] Test coverage validated (90/75/60/85 thresholds)
- [ ] Documentation updated
- [ ] Integration tests pass (≥75% coverage)
- [ ] E2E tests pass for affected features (≥60% coverage)
- [ ] Overall system coverage ≥85%
- [ ] No temporary fixes remain unresolved
- [ ] Rollback plan documented and tested

---

## 🔍 DEBUGGING PROTOCOL

### Staff Engineer Debugging Standards

**Requirements**:
- Act as staff software engineer with senior-level debugging expertise
- Perform comprehensive debugging before applying fixes
- Achieve 95% confidence level before implementing solutions
- Follow systematic debugging methodology
- Document debugging process and findings

### Systematic Debugging Workflow

1. **🔍 PROBLEM ANALYSIS**: Understand issue completely before attempting fixes
2. **📊 DATA GATHERING**: Collect logs, metrics, error messages, reproduction steps
3. **🔬 ROOT CAUSE INVESTIGATION**: Trace issue to fundamental cause
4. **🧪 HYPOTHESIS FORMATION**: Develop testable hypotheses
5. **✅ VALIDATION TESTING**: Verify hypotheses with targeted tests
6. **📋 SOLUTION DESIGN**: Design fix based on validated root cause
7. **🎯 CONFIDENCE ASSESSMENT**: Ensure 95% confidence before implementation
8. **🧪 TEST CREATION**: Create comprehensive tests following TDD principles
9. **🚀 IMPLEMENTATION**: Apply fix after confidence and tests complete

### Pre-Implementation Checklist

Before writing implementation code, complete:
- [ ] Root cause identified with 95% confidence
- [ ] Comprehensive test suite written (following TDD principles)
- [ ] Test coverage plan documented
- [ ] Integration test scenarios defined
- [ ] Regression test scenarios defined
- [ ] Security test scenarios defined (if applicable)
- [ ] Error handling test scenarios defined

### Confidence Assessment Criteria

- **95% Confidence Required**: Clear understanding of root cause
- **Reproducible Issue**: Problem consistently reproducible
- **Solution Validation**: Fix addresses identified root cause
- **Impact Assessment**: Understand potential side effects and risks
- **Testing Strategy**: Clear plan to validate the fix

### When NOT to Apply Fixes

- **< 95% Confidence**: Insufficient understanding of issue
- **Unclear Root Cause**: Guessing or applying speculative fixes
- **Insufficient Data**: Inadequate debugging information
- **High Risk Changes**: Could cause system instability
- **Production Impact**: Could affect customer experience

### Escalation Protocol

- Escalate when debugging exceeds expertise level
- Request additional resources for specialized knowledge
- Always document debugging process and findings
- Propose systematic approach for complex issues

---

## 📚 DOCUMENTATION & GOVERNANCE

### Requirements for Every Change

**Compliance & Standards**:
- Comply with security standards, privacy regulations, reliability requirements
- Follow established coding standards, architectural patterns, best practices
- Include proper error handling, input validation, edge case management
- Implement proper logging (non-sensitive), monitoring, observability

**Documentation & Governance**:
- Include comprehensive documentation and change impact assessment
- Have appropriate code review and approval for infrastructure changes
- Include detailed rollback procedures and emergency response plans
- Update relevant documentation, README files, architectural decisions

### PR Templates

**PR Title Format**:
```
[RISK-{level}] {short description} — {service}
```

**PR Description Template**:
```markdown
## Risk Assessment
- **Risk level**: {1-4}
- **Justification**: {brief explanation}

## Summary of Change
{Clear description of what changed and why}

## Safety & Compliance Check
- [ ] No secrets/PII exposed
- [ ] Security controls maintained
- [ ] Compliance requirements met
- [ ] Data integrity preserved

## Tests Run & Results
- [ ] Unit tests: {coverage %}
- [ ] Integration tests: {coverage %}
- [ ] E2E tests: {status}
- [ ] Overall coverage: {%}

## Rollback Plan
{Step-by-step rollback instructions}

## Monitoring to Watch
- **Metrics**: {list key metrics}
- **Alarms**: {thresholds for rollback}
- **Health checks**: {validation criteria}

## Approvals Required
- [ ] {Role}: {Name/Status}

## Decision Rationale
{Alternatives considered and reasoning}
```

### Refusal & Alternative Proposal

If request would violate security/compliance, expose secrets/PII, or degrade availability:

**Refuse and provide safe alternatives:**

> "I cannot perform X because it would {expose secrets / violate compliance / affect stability}. Safer options:
> 1. {Safe alternative 1}
> 2. {Safe alternative 2}
> 3. Schedule approved change window with Security/SRE present"

---

## ⚖️ ENFORCEMENT & CONSEQUENCES (MANDATORY)

### Violation Detection & Response

**Automatic Detection:**
- Pre-commit hooks will detect configuration changes
- CI/CD pipelines will flag unauthorized modifications
- Code review processes will catch violations
- Automated audits will identify non-compliant changes

**Immediate Actions on Violation:**
1. **BLOCK** - All commits and deployments are blocked
2. **REVERT** - Changes are automatically reverted
3. **NOTIFY** - All stakeholders are immediately notified
4. **INVESTIGATE** - Root cause analysis is conducted
5. **DOCUMENT** - Violation is recorded for audit trail

### Escalation Matrix

**Level 1 - Minor Violation:**
- Warning issued
- Additional review required
- Training recommended

**Level 2 - Moderate Violation:**
- Code review blocked
- Approval process required
- Documentation review mandatory

**Level 3 - Major Violation:**
- Deployment blocked
- Security review required
- Architecture team involvement

**Level 4 - Critical Violation:**
- All development halted
- Emergency response activated
- Executive notification required

### Compliance Monitoring

**Daily Checks:**
- Configuration change audit
- Build system validation
- Security policy compliance

**Weekly Reviews:**
- Change approval process review
- Violation trend analysis
- Process improvement recommendations

**Monthly Assessments:**
- Full compliance audit
- Training effectiveness review
- Policy update recommendations

---

## 🎯 FINAL RULES SUMMARY

1. **Default to conservative** - preserve security & data integrity when unsure
2. **Make minimal change** - solve the problem with reversible feature flags
3. **Automate everything** - tests, masking, observability, rollback
4. **Document everything** - produce decision record for audit
5. **Follow Risk-Based flow** - classify changes and follow appropriate process
6. **Test comprehensively** - meet coverage requirements (90/75/60/85)
7. **Run all tests** - before commit and GitHub push
8. **Fix root causes** - no temporary workarounds as final solutions
9. **Reuse existing patterns** - never create duplicates without justification
10. **Debug systematically** - achieve 95% confidence before implementing fixes
11. **Act as staff engineer** - perform proper analysis before implementation
12. **Production first** - customer impact minimization is paramount
13. **NO TEMPORARY FIXES** - absolutely forbidden, fix root causes only
14. **NO UNAUTHORIZED CHANGES** - all config/gradle/library/infra changes require explicit approval

---

## 📖 REFERENCE DOCUMENTATION

**Development**:
- Architecture Patterns: [/docs/development/ARCHITECTURE_PATTERNS.md](/docs/development/ARCHITECTURE_PATTERNS.md)
- Build Commands: [/docs/development/BUILD.md](/docs/development/BUILD.md)
- Development Guide: [/docs/development/DEVELOPMENT_GUIDE.md](/docs/development/DEVELOPMENT_GUIDE.md)
- Best Practices: [/docs/development/BEST_PRACTICES_SUMMARY.md](/docs/development/BEST_PRACTICES_SUMMARY.md)

**Architecture**:
- Architecture Overview: [/docs/architecture/README.md](/docs/architecture/README.md)
- System Overview: [/ARCHITECTURE.md](/ARCHITECTURE.md)

**Operations**:
- Docker & Deployment: [/docs/operations/DOCKER_DEPLOYMENT.md](/docs/operations/DOCKER_DEPLOYMENT.md)
- Deployment Guide: [/docs/operations/DEPLOYMENT.md](/docs/operations/DEPLOYMENT.md)
- Testing Strategy: [/TESTING.md](/TESTING.md)
- Troubleshooting: [/docs/troubleshooting/](/docs/troubleshooting/)

---

**Version**: 1.0
**Last Updated**: 2025-01-27
**Production Environment**: Active
**AI Moderation Service Standards**: Added
**TDD Enforcement Rules**: Enhanced
