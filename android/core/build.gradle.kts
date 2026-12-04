plugins { id("org.jetbrains.kotlin.jvm") }

kotlin { jvmToolchain(17) }

// The pure core has no Android or ARCore code, so its checks run on the PC:  gradle :core:checks
tasks.register<JavaExec>("checks") {
    dependsOn("testClasses")
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set("ChecksKt")
}
