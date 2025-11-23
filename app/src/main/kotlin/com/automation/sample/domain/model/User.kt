package com.automation.sample.domain.model

import com.automation.annotations.domain.*

/**
 * EXAMPLE 1: Domain Entity Generation
 *
 * The @GenerateEntity annotation generates a data class from this specification.
 * This is the domain model - pure business object with no framework dependencies.
 *
 * KSP will generate:
 * ```kotlin
 * data class User(
 *     val id: String,
 *     val name: String,
 *     val email: String,
 *     val avatarUrl: String? = null,
 *     val isActive: Boolean = true
 * )
 * ```
 */
@GenerateEntity(name = "User")
interface UserSpec {
    @EntityProperty
    val id: String

    @EntityProperty
    val name: String

    @EntityProperty
    val email: String

    @EntityProperty(nullable = true)
    val avatarUrl: String?

    @EntityProperty(defaultValue = "true")
    val isActive: Boolean
}

/**
 * EXAMPLE 2: Value Object with Validation
 *
 * Value objects are immutable and defined by their attributes.
 * The @GenerateValueObject annotation creates an inline class with validation.
 *
 * KSP will generate:
 * ```kotlin
 * @JvmInline
 * value class Email private constructor(val value: String) {
 *     companion object {
 *         private val pattern = "^[A-Za-z0-9+_.-]+@(.+)$".toRegex()
 *
 *         fun create(value: String): Result<Email> { ... }
 *         fun createUnsafe(value: String): Email { ... }
 *     }
 * }
 * ```
 */
@GenerateValueObject(name = "Email")
interface EmailSpec {
    @ValueProperty
    @Validation(
        pattern = "^[A-Za-z0-9+_.-]+@(.+)$",
        message = "Invalid email format"
    )
    val value: String
}

/**
 * EXAMPLE 3: Value Object with Length Validation
 */
@GenerateValueObject(name = "Username")
interface UsernameSpec {
    @ValueProperty
    @Validation(
        minLength = 3,
        maxLength = 20,
        pattern = "^[a-zA-Z0-9_]+$",
        message = "Username must be 3-20 characters, alphanumeric and underscores only"
    )
    val value: String
}

/**
 * EXAMPLE 4: Result Type Generation
 *
 * Generates sealed class for type-safe error handling.
 *
 * KSP will generate:
 * ```kotlin
 * sealed class UserResult {
 *     data class Success(val data: User) : UserResult()
 *     sealed class Error : UserResult() {
 *         data class NotFound(val message: String, val cause: Throwable? = null) : Error()
 *         data class NetworkError(val message: String, val cause: Throwable? = null) : Error()
 *         data class Unknown(val throwable: Throwable) : Error()
 *     }
 *     data object Loading : UserResult()
 * }
 * ```
 */
@GenerateResult(
    name = "UserResult",
    successType = User::class,
    errorTypes = ["NotFound", "NetworkError", "ValidationError"]
)
interface UserResultSpec

// Manual User class for demonstration (would be generated in real usage)
data class User(
    val id: String,
    val name: String,
    val email: String,
    val avatarUrl: String? = null,
    val isActive: Boolean = true
)
