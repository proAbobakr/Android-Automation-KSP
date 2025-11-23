package com.automation.annotations.domain

import kotlin.reflect.KClass

/**
 * KSP Annotation: Generates a domain entity (model) class.
 *
 * Domain entities are pure Kotlin data classes that represent
 * business objects in the domain layer.
 *
 * @param name The entity name
 *
 * Example:
 * ```kotlin
 * @GenerateEntity(name = "User")
 * interface UserSpec {
 *     @EntityProperty val id: String
 *     @EntityProperty val name: String
 *     @EntityProperty val email: String
 *     @EntityProperty(nullable = true) val avatarUrl: String?
 *     @EntityProperty val createdAt: LocalDateTime
 * }
 * ```
 *
 * Generated:
 * ```kotlin
 * data class User(
 *     val id: String,
 *     val name: String,
 *     val email: String,
 *     val avatarUrl: String? = null,
 *     val createdAt: LocalDateTime
 * )
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateEntity(
    val name: String = ""
)

/**
 * Marks a property for the generated entity.
 *
 * @param nullable Whether the property is nullable
 * @param defaultValue Default value expression
 */
@Target(AnnotationTarget.PROPERTY, AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
annotation class EntityProperty(
    val nullable: Boolean = false,
    val defaultValue: String = ""
)

/**
 * KSP Annotation: Generates a Mapper between two types.
 *
 * @param fromClass Source class
 * @param toClass Target class
 * @param name Mapper name
 *
 * Example:
 * ```kotlin
 * @GenerateMapper(
 *     fromClass = UserDto::class,
 *     toClass = User::class,
 *     name = "UserDto"
 * )
 * interface UserDtoMapperSpec {
 *     @MapField(from = "userId", to = "id")
 *     @MapField(from = "userName", to = "name")
 *     @MapField(from = "userEmail", to = "email")
 *     @MapField(from = "avatarUrl", to = "avatarUrl")
 *     @MapField(
 *         from = "createdAtTimestamp",
 *         to = "createdAt",
 *         transformer = "TimestampToDateTimeMapper"
 *     )
 *     fun map(from: UserDto): User
 * }
 * ```
 *
 * Generated:
 * ```kotlin
 * object UserDtoMapper {
 *     fun map(from: UserDto): User = User(
 *         id = from.userId,
 *         name = from.userName,
 *         email = from.userEmail,
 *         avatarUrl = from.avatarUrl,
 *         createdAt = TimestampToDateTimeMapper.map(from.createdAtTimestamp)
 *     )
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateMapper(
    val fromClass: KClass<*>,
    val toClass: KClass<*>,
    val name: String = ""
)

/**
 * Defines field mapping between source and target.
 *
 * @param from Source field name
 * @param to Target field name
 * @param transformer Optional transformer for type conversion
 */
@Target(AnnotationTarget.FUNCTION, AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
@Repeatable
annotation class MapField(
    val from: String,
    val to: String,
    val transformer: String = ""
)

/**
 * KSP Annotation: Generates a sealed Result wrapper for domain operations.
 *
 * @param name The result type name
 * @param successType The success data type
 * @param errorTypes Custom error types to generate
 *
 * Example:
 * ```kotlin
 * @GenerateResult(
 *     name = "UserResult",
 *     successType = User::class,
 *     errorTypes = ["NotFound", "NetworkError", "ValidationError"]
 * )
 * interface UserResultSpec
 * ```
 *
 * Generated:
 * ```kotlin
 * sealed class UserResult {
 *     data class Success(val data: User) : UserResult()
 *     sealed class Error : UserResult() {
 *         data class NotFound(val message: String) : Error()
 *         data class NetworkError(val cause: Throwable) : Error()
 *         data class ValidationError(val errors: List<String>) : Error()
 *     }
 *     object Loading : UserResult()
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateResult(
    val name: String = "",
    val successType: KClass<*> = Any::class,
    val errorTypes: Array<String> = []
)

/**
 * KSP Annotation: Generates value objects with validation.
 *
 * @param name The value object name
 *
 * Example:
 * ```kotlin
 * @GenerateValueObject(name = "Email")
 * interface EmailSpec {
 *     @ValueProperty
 *     @Validation(pattern = "^[A-Za-z0-9+_.-]+@(.+)$", message = "Invalid email format")
 *     val value: String
 * }
 * ```
 *
 * Generated:
 * ```kotlin
 * @JvmInline
 * value class Email private constructor(val value: String) {
 *     companion object {
 *         private val pattern = "^[A-Za-z0-9+_.-]+@(.+)$".toRegex()
 *
 *         fun create(value: String): Result<Email> {
 *             return if (pattern.matches(value)) {
 *                 Result.success(Email(value))
 *             } else {
 *                 Result.failure(IllegalArgumentException("Invalid email format"))
 *             }
 *         }
 *
 *         fun createUnsafe(value: String): Email {
 *             require(pattern.matches(value)) { "Invalid email format" }
 *             return Email(value)
 *         }
 *     }
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateValueObject(
    val name: String = ""
)

/**
 * Marks the value property in a value object specification.
 */
@Target(AnnotationTarget.PROPERTY)
@Retention(AnnotationRetention.SOURCE)
annotation class ValueProperty

/**
 * Adds validation to a value object property.
 *
 * @param pattern Regex pattern for validation
 * @param message Error message if validation fails
 * @param minLength Minimum length (for strings)
 * @param maxLength Maximum length (for strings)
 * @param min Minimum value (for numbers)
 * @param max Maximum value (for numbers)
 */
@Target(AnnotationTarget.PROPERTY)
@Retention(AnnotationRetention.SOURCE)
annotation class Validation(
    val pattern: String = "",
    val message: String = "Validation failed",
    val minLength: Int = -1,
    val maxLength: Int = -1,
    val min: Double = Double.MIN_VALUE,
    val max: Double = Double.MAX_VALUE
)
